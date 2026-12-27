#![cfg(feature = "media")]

use std::{
    io::{Read, Write},
    process::{Child, Command, Output, Stdio},
    thread,
    time::{Duration, Instant},
};

#[cfg(target_os = "macos")]
use fluxen::{
    io::{FrameRate, FrameSequence, FrameStream, Input, PixelFormat},
    sobel_rgba8,
};
#[cfg(target_os = "macos")]
use std::sync::mpsc;
#[cfg(target_os = "macos")]
use std::sync::{Arc, Mutex};

fn cli_command() -> Command {
    Command::new(env!("CARGO_BIN_EXE_mforge"))
}

fn run_cli(args: &[&str]) -> Output {
    cli_command()
        .args(args)
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .output()
        .expect("CLI process should start")
}

#[cfg(target_os = "macos")]
#[test]
fn render_honors_an_explicit_wgpu_backend_selection() {
    let directory = TemporaryDirectory::new("motionforge-cli-backend-choice");
    let source = directory.path().join("source.png");
    let destination = directory.path().join("out.png");
    image::RgbaImage::from_pixel(17, 13, image::Rgba([43, 71, 139, 255]))
        .save(&source)
        .unwrap();
    let result = run_cli(&[
        "-i",
        &format!("still:{}", source.display()),
        "-vf",
        "sobel",
        "-o",
        destination.to_str().unwrap(),
    ]);
    let diagnostic = output_text(&result);
    assert_eq!(result.status.code(), Some(1), "{diagnostic}");
    assert!(diagnostic.contains("WGPU_BACKEND"), "{diagnostic}");
    assert!(!destination.exists());
}

fn wait_with_timeout(mut child: Child, timeout: Duration) -> Output {
    let started = Instant::now();
    loop {
        if child
            .try_wait()
            .expect("CLI process status should be readable")
            .is_some()
        {
            return child
                .wait_with_output()
                .expect("CLI output should be collected");
        }

        if started.elapsed() >= timeout {
            let _ = child.kill();
            let _ = child.wait();
            panic!("CLI did not exit within {timeout:?}");
        }

        thread::sleep(Duration::from_millis(10));
    }
}

fn output_text(output: &Output) -> String {
    format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

#[cfg(target_os = "macos")]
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

#[cfg(target_os = "macos")]
struct InteractiveTui {
    child: Option<Child>,
    input: Option<std::process::ChildStdin>,
    captured: Arc<Mutex<Vec<u8>>>,
    reader: Option<thread::JoinHandle<Vec<u8>>>,
}

#[cfg(target_os = "macos")]
struct TemporaryDirectory(std::path::PathBuf);

#[cfg(target_os = "macos")]
impl TemporaryDirectory {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("temporary directory should be created");
        Self(path)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

#[cfg(target_os = "macos")]
impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(target_os = "macos")]
impl InteractiveTui {
    fn spawn(input_binding: Option<&str>) -> Self {
        Self::spawn_with_backend(input_binding, "motionforge-invalid-backend")
    }

    fn spawn_with_backend(input_binding: Option<&str>, backend: &str) -> Self {
        Self::spawn_with_graph(input_binding, backend, None)
    }

    fn spawn_with_graph(
        input_binding: Option<&str>,
        backend: &str,
        graph: Option<&std::path::Path>,
    ) -> Self {
        Self::spawn_with_controls(input_binding, backend, graph, false)
    }

    fn spawn_with_controls(
        input_binding: Option<&str>,
        backend: &str,
        graph: Option<&std::path::Path>,
        keyboard_only: bool,
    ) -> Self {
        let mut child = Command::new("script")
            .args([
                "-q",
                "/dev/null",
                "/bin/sh",
                "-c",
                "stty rows 30 columns 110; executable=$1; source=$2; graph=$3; controls=$4; set -- tui; if [ -n \"$graph\" ]; then set -- \"$@\" \"$graph\"; fi; if [ -n \"$source\" ]; then set -- \"$@\" -i \"$source\"; fi; if [ \"$controls\" = keyboard ]; then export TERM=dumb; unset TERM_PROGRAM; set -- \"$@\" --no-mouse --image-protocol auto; fi; exec \"$executable\" \"$@\"",
                "sh",
                env!("CARGO_BIN_EXE_mforge"),
                input_binding.unwrap_or_default(),
            ])
            .arg(graph.unwrap_or_else(|| std::path::Path::new("")))
            .arg(if keyboard_only { "keyboard" } else { "default" })
            .env("WGPU_BACKEND", backend)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("macOS script should create a pseudo-terminal");
        let stdout = child.stdout.take().expect("script stdout should be piped");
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
            input: Some(child.stdin.take().expect("script stdin should be piped")),
            child: Some(child),
            captured,
            reader: Some(reader),
        }
    }

    fn wait_for(&self, marker: &str, timeout: Duration) -> bool {
        let started = Instant::now();
        loop {
            if self
                .captured
                .lock()
                .expect("PTY capture mutex should not be poisoned")
                .windows(marker.len())
                .any(|window| window == marker.as_bytes())
            {
                return true;
            }
            if started.elapsed() >= timeout {
                return false;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    fn wait_for_terminal_text(&self, marker: &str, timeout: Duration) -> bool {
        self.wait_for_terminal_text_since(0, marker, timeout)
    }

    fn capture_position(&self) -> usize {
        self.captured
            .lock()
            .expect("PTY capture mutex should not be poisoned")
            .len()
    }

    fn wait_for_terminal_text_since(&self, offset: usize, marker: &str, timeout: Duration) -> bool {
        let marker = marker.split_whitespace().collect::<String>();
        let started = Instant::now();
        loop {
            let captured = self
                .captured
                .lock()
                .expect("PTY capture mutex should not be poisoned")[offset..]
                .to_vec();
            let text = strip_terminal_control(&String::from_utf8_lossy(&captured));
            // Incremental repaints can leave existing spaces on screen without emitting them.
            if text
                .split_whitespace()
                .collect::<String>()
                .contains(&marker)
            {
                return true;
            }
            if started.elapsed() >= timeout {
                return false;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    fn send(&mut self, input: &[u8]) {
        self.input
            .as_mut()
            .expect("TUI stdin should remain open")
            .write_all(input)
            .expect("PTY should accept TUI input");
    }

    fn send_text(&mut self, text: &str) {
        for byte in text.bytes() {
            self.send(&[byte]);
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn close(mut self) -> Output {
        drop(self.input.take());
        let mut child = self.child.take().expect("TUI child should exist");
        let started = Instant::now();
        loop {
            if child
                .try_wait()
                .expect("TUI process status should be readable")
                .is_some()
            {
                let status = child.wait().expect("TUI process should be reaped");
                let stdout = self
                    .reader
                    .take()
                    .expect("PTY stdout reader should exist")
                    .join()
                    .expect("PTY stdout reader should exit");
                let stderr = child
                    .stderr
                    .take()
                    .and_then(|mut stderr| {
                        let mut text = Vec::new();
                        stderr.read_to_end(&mut text).ok().map(|_| text)
                    })
                    .unwrap_or_default();
                return Output {
                    status,
                    stdout,
                    stderr,
                };
            }
            if started.elapsed() >= Duration::from_secs(5) {
                let _ = child.kill();
                let _ = child.wait();
                let captured = self
                    .captured
                    .lock()
                    .expect("PTY output capture should remain available")
                    .clone();
                let raw_tail = captured
                    .iter()
                    .rev()
                    .take(600)
                    .copied()
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect::<Vec<_>>();
                let raw_tail = String::from_utf8_lossy(&raw_tail);
                let captured = strip_terminal_control(&String::from_utf8_lossy(&captured));
                let mut tail = captured.chars().rev().take(1600).collect::<String>();
                tail = tail.chars().rev().collect();
                panic!(
                    "TUI PTY process did not exit within five seconds; recent output:\n{tail}\nraw tail: {raw_tail:?}"
                );
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    fn terminate(mut self) -> String {
        drop(self.input.take());
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
        let captured = self
            .captured
            .lock()
            .expect("PTY output capture should remain available")
            .clone();
        strip_terminal_control(&String::from_utf8_lossy(&captured))
    }
}

#[cfg(target_os = "macos")]
fn create_test_sequence(pattern: &std::path::Path, frame_count: u32) {
    let mut child = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgba",
            "-video_size",
            "17x13",
            "-framerate",
            "25",
            "-i",
            "pipe:0",
            "-frames:v",
            &frame_count.to_string(),
            "-start_number",
            "1",
        ])
        .arg(pattern)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("FFmpeg is required for TUI render fixtures");
    let mut stdin = child.stdin.take().expect("FFmpeg stdin should be piped");
    for frame in 0..frame_count {
        let mut pixels = Vec::with_capacity(17 * 13 * 4);
        for y in 0..13_u32 {
            for x in 0..17_u32 {
                let impulse = x == 8 && y == 6;
                pixels.extend_from_slice(&[
                    if impulse {
                        255
                    } else {
                        (x * 11 + y * 3 + frame * 31) as u8
                    },
                    (x * 5 + y * 17 + frame * 23) as u8,
                    (x * 19 + y * 7 + frame * 13) as u8,
                    255,
                ]);
            }
        }
        stdin
            .write_all(&pixels)
            .expect("FFmpeg should accept frame pixels");
    }
    drop(stdin);
    let output = child.wait_with_output().expect("FFmpeg should finish");
    assert!(
        output.status.success(),
        "fixture generation failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(target_os = "macos")]
impl Drop for InteractiveTui {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        drop(self.input.take());
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

#[test]
fn help_uses_mforge_name_and_lists_cli_commands() {
    let output = run_cli(&["--help"]);
    let text = output_text(&output);

    assert!(output.status.success(), "--help failed:\n{text}");
    assert!(
        text.contains("mforge"),
        "help omits executable name:\n{text}"
    );
    assert!(
        text.contains("filters"),
        "help omits filter discovery:\n{text}"
    );
    for command in ["tui", "video", "sequence", "exr"] {
        assert!(
            text.contains(command),
            "help omits existing {command} command:\n{text}"
        );
    }
}

#[test]
fn help_advertises_filtergraph_options_and_existing_media_commands() {
    let output = run_cli(&["--help"]);
    let text = output_text(&output);

    assert!(output.status.success(), "--help failed:\n{text}");
    for option in [
        "-i",
        "--filter-complex",
        "--filter-syntax",
        "-map",
        "--print-graph",
        "-vf",
    ] {
        assert!(
            text.contains(option),
            "help does not advertise {option}:\n{text}"
        );
    }
    for command in ["video", "sequence", "exr", "filters"] {
        assert!(
            text.contains(command),
            "help omits existing {command} command:\n{text}"
        );
    }
}

#[test]
fn filters_lists_executable_operations_without_gpu_startup() {
    let output = run_cli(&["filters"]);
    let text = String::from_utf8_lossy(&output.stdout);
    let rows = text.lines().collect::<Vec<_>>();

    assert!(
        output.status.success(),
        "filter listing failed:\n{}",
        output_text(&output)
    );
    assert_eq!(
        rows,
        [
            "Available filters:",
            "  Gaussian Blur  Apply a Gaussian blur (radius, sigma)",
            "  Exposure       Adjust RGB exposure in stops",
            "  Gamma          Adjust encoded RGB midtones with a reciprocal gamma exponent",
            "  Saturation     Adjust RGB saturation around encoded luminance",
            "  Levels         Adjust encoded RGB black point, white point and gamma",
            "  White Balance  Adjust color temperature and tint",
            "  Vibrance       Adjust saturation with stronger effect on muted colors",
            "  Sharpen        Sharpen luminance with a clamped 3×3 unsharp mask",
            "  Warp           Translate sampling by integer pixels with a transparent border",
            "  Glow           Create a coverage-preserving Gaussian halo in linear light",
            "  Bloom          Spread selected highlights through a linear-light pyramid",
            "  Sobel          Compute image gradients",
            "  Shuffle        Route RGBA channels from synchronized inputs",
            "  Blend          Composite background and foreground with an optional alpha, gray or label matte",
            "  Lens Flare     Add a configured procedural optical flare",
            "  Panorama       Register and feather an unordered still-image set",
            "  Multifocus     Combine registered still images with different focus distances",
            "  Object Marker  Export GPU-generated labels and optional contours",
        ],
        "filter catalogue must list every executable filtergraph operation"
    );
    assert!(
        output.stderr.is_empty(),
        "unexpected filter-list diagnostics: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn filters_json_contains_complete_machine_readable_contracts_without_gpu_startup() {
    let output = run_cli(&["filters", "--format", "json"]);
    let text = String::from_utf8_lossy(&output.stdout);

    assert!(
        output.status.success(),
        "JSON filter catalogue failed:\n{}",
        output_text(&output)
    );
    assert!(output.stderr.is_empty(), "unexpected diagnostics: {text}");

    let catalogue: serde_json::Value = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("catalogue is not valid JSON: {error}: {text}"));
    let filters = catalogue
        .as_array()
        .expect("JSON catalogue should be an array of filter records");
    let names = filters
        .iter()
        .map(|filter| {
            filter["name"]
                .as_str()
                .expect("filter record should contain a name")
        })
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        [
            "blur",
            "exposure",
            "gamma",
            "saturation",
            "levels",
            "white-balance",
            "vibrance",
            "sharpen",
            "warp",
            "glow",
            "bloom",
            "sobel",
            "shuffle",
            "blend",
            "lens-flare",
            "panorama",
            "multifocus",
            "object-marker",
        ],
        "catalogue should enumerate every executable filtergraph operation"
    );

    for filter in filters {
        for field in [
            "description",
            "inputs",
            "outputs",
            "parameters",
            "media",
            "temporal",
            "backend",
            "example",
        ] {
            assert!(
                !filter[field].is_null(),
                "{} is missing required field {field}",
                filter["name"]
            );
        }
        assert!(
            filter["description"]
                .as_str()
                .is_some_and(|value| !value.is_empty())
        );
        assert!(filter["inputs"].is_array());
        assert!(filter["outputs"].is_array());
        assert!(filter["parameters"].is_array());
        assert!(filter["media"].is_array());
        assert!(
            filter["example"]
                .as_str()
                .is_some_and(|value| !value.is_empty())
        );
        for parameter in filter["parameters"].as_array().unwrap() {
            assert!(parameter["name"].is_string());
            assert!(!parameter["default"].is_null());
        }
    }
}

#[test]
fn filters_detail_shows_parameters_pads_media_and_example() {
    let output = run_cli(&["filters", "blend"]);
    let text = String::from_utf8_lossy(&output.stdout);

    assert!(
        output.status.success(),
        "filter detail failed:\n{}",
        output_text(&output)
    );
    for expected in [
        "Blend",
        "Inputs:",
        "Outputs:",
        "Parameters:",
        "mode",
        "opacity",
        "Media:",
        "Example:",
        "[base][foreground][matte]blend=",
    ] {
        assert!(
            text.contains(expected),
            "blend detail omits {expected:?}:\n{text}"
        );
    }
}

#[test]
fn object_marker_filter_catalogue_promotes_the_typed_command_example() {
    let output = run_cli(&["filters", "object-marker", "--format", "json"]);
    assert!(
        output.status.success(),
        "Object Marker detail should be available without GPU startup:\n{}",
        output_text(&output)
    );
    let detail: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("filter detail should be valid JSON");
    let example = detail[0]["example"]
        .as_str()
        .expect("filter detail should contain an example");
    assert!(example.starts_with("mforge object-marker -i "));
    assert!(example.contains("--labels"));
    assert!(example.contains("--contours"));
}

#[test]
fn filters_rejects_unknown_names_and_output_formats_without_gpu_startup() {
    let unknown_name = run_cli(&["filters", "not-a-filter"]);
    assert!(!unknown_name.status.success());
    assert!(
        output_text(&unknown_name).contains("unknown filter"),
        "unknown filter should produce an actionable diagnostic:\n{}",
        output_text(&unknown_name)
    );

    let unknown_format = run_cli(&["filters", "--format", "xml"]);
    assert!(!unknown_format.status.success());
    assert!(
        output_text(&unknown_format).contains("format"),
        "unknown catalogue format should identify the format argument:\n{}",
        output_text(&unknown_format)
    );
}

#[test]
fn no_arguments_in_non_interactive_mode_print_help_and_exit_promptly() {
    let child = cli_command()
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("CLI process should start");
    let output = wait_with_timeout(child, Duration::from_secs(2));
    let text = output_text(&output);

    assert!(
        output.status.success(),
        "non-interactive invocation failed:\n{text}"
    );
    assert!(
        text.to_ascii_lowercase().contains("usage"),
        "non-interactive invocation did not print help:\n{text}"
    );
    assert!(
        text.contains("mforge"),
        "help omits executable name:\n{text}"
    );
}

#[test]
fn explicit_tui_rejects_non_interactive_terminal_before_backend_setup() {
    let output = cli_command()
        .args(["tui"])
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("CLI process should start");
    let text = output_text(&output);

    assert!(
        !output.status.success(),
        "non-interactive TUI unexpectedly succeeded:\n{text}"
    );
    assert!(
        text.to_ascii_lowercase().contains("terminal"),
        "explicit TUI should explain the terminal requirement before backend setup:\n{text}"
    );
    assert!(
        !text.contains("WGPU_BACKEND"),
        "TUI startup must not initialize a GPU backend:\n{text}"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn explicit_tui_survives_resize_and_restores_terminal_inside_a_pseudo_terminal() {
    let mut child = Command::new("script")
        .args([
            "-q",
            "/dev/null",
            "/bin/sh",
            "-c",
            "stty rows 30 columns 110; (sleep 0.2; stty rows 24 columns 88) & exec \"$1\" tui",
            "sh",
            env!("CARGO_BIN_EXE_mforge"),
        ])
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("macOS script should create a pseudo-terminal");
    let mut tui_input = child.stdin.take().expect("script stdin should be piped");
    thread::sleep(Duration::from_millis(500));
    tui_input
        .write_all(b"q")
        .expect("quit key should be sent to the TUI");

    let output = wait_with_timeout(child, Duration::from_secs(5));
    let text = output_text(&output);
    assert!(output.status.success(), "TUI PTY session failed:\n{text}");
    assert!(
        text.contains("Canvas") && text.contains("Sources"),
        "interactive terminal did not render the graph canvas:\n{text}"
    );
    for restore_sequence in ["\u{1b}[?1049l", "\u{1b}[?25h", "\u{1b}[?1006l"] {
        assert!(
            text.contains(restore_sequence),
            "TUI did not restore terminal state with {restore_sequence:?}:\n{text}"
        );
    }
    assert!(
        !text.contains("WGPU_BACKEND"),
        "editing must not initialize a GPU backend:\n{text}"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn bare_invocation_opens_canvas_and_restores_terminal_inside_a_pseudo_terminal() {
    let mut child = Command::new("script")
        .args([
            "-q",
            "/dev/null",
            "/bin/sh",
            "-c",
            "stty rows 30 columns 110; exec \"$1\"",
            "sh",
            env!("CARGO_BIN_EXE_mforge"),
        ])
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("macOS script should create a pseudo-terminal");
    let stdout = child.stdout.take().expect("script stdout should be piped");
    let (ready_sender, ready_receiver) = mpsc::channel();
    let stdout_reader = thread::spawn(move || {
        let mut stdout = stdout;
        let mut captured = Vec::new();
        let mut chunk = [0; 4096];
        let mut notified = false;
        loop {
            let bytes_read = stdout
                .read(&mut chunk)
                .expect("PTY stdout should be readable");
            if bytes_read == 0 {
                break;
            }
            captured.extend_from_slice(&chunk[..bytes_read]);
            if !notified
                && captured
                    .windows(b"Canvas".len())
                    .any(|window| window == b"Canvas")
            {
                let _ = ready_sender.send(());
                notified = true;
            }
        }
        captured
    });
    let mut tui_input = child.stdin.take().expect("script stdin should be piped");
    let readiness = ready_receiver.recv_timeout(Duration::from_secs(3));
    if readiness.is_ok() {
        tui_input
            .write_all(b"q")
            .expect("quit key should be sent after the canvas renders");
    } else {
        let _ = child.kill();
    }
    drop(tui_input);

    let mut output = wait_with_timeout(child, Duration::from_secs(5));
    output.stdout = stdout_reader
        .join()
        .expect("PTY stdout reader should exit after the child closes the terminal");
    let text = output_text(&output);
    assert!(
        readiness.is_ok(),
        "bare interactive invocation did not render Canvas before the readiness timeout:\n{text}"
    );
    assert!(
        output.status.success(),
        "bare TUI PTY session failed:\n{text}"
    );
    assert!(
        text.contains("Canvas") && text.contains("Sources"),
        "bare interactive invocation did not render the graph canvas:\n{text}"
    );
    for restore_sequence in ["\u{1b}[?1049l", "\u{1b}[?25h", "\u{1b}[?1006l"] {
        assert!(
            text.contains(restore_sequence),
            "bare TUI invocation did not restore terminal state with {restore_sequence:?}:\n{text}"
        );
    }
    assert!(
        !text.contains("WGPU_BACKEND"),
        "editing must not initialize a GPU backend:\n{text}"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn tui_exposes_a_direct_render_shortcut() {
    let mut tui = InteractiveTui::spawn(None);
    assert!(
        tui.wait_for("Canvas", Duration::from_secs(3)),
        "canvas did not render"
    );
    tui.send(b"e");
    assert!(
        tui.wait_for("Added", Duration::from_secs(2)),
        "Sobel node was not added"
    );
    tui.send(b"\x1b[15~");
    let output_prompt = tui.wait_for("Output path", Duration::from_secs(2));
    tui.send(b"\x1b");
    thread::sleep(Duration::from_millis(50));
    tui.send(b"q");
    let output = tui.close();
    let text = output_text(&output);
    assert!(output.status.success(), "TUI PTY session failed:\n{text}");
    assert!(
        output_prompt,
        "F5 should open the graph output prompt:\n{text}"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn tui_rejects_existing_destinations_without_touching_them_or_starting_gpu() {
    let temp = TemporaryDirectory::new("motionforge-tui-output-conflict");
    let target = temp.path().join("existing-sequence");
    std::fs::create_dir_all(&target).expect("existing output directory should be created");
    let sentinel = target.join("keep.txt");
    let input = format!("base={}", temp.path().join("missing-%03d.png").display());
    let video = temp.path().join("existing.mp4");
    for (target, sentinel) in [(&target, &sentinel), (&video, &video)] {
        let expected = b"preserve this destination";
        std::fs::write(sentinel, expected).expect("destination sentinel should be written");
        let mut tui = InteractiveTui::spawn(Some(&input));
        assert!(
            tui.wait_for("Canvas", Duration::from_secs(3)),
            "canvas did not render"
        );
        tui.send(b"e");
        assert!(
            tui.wait_for("Added", Duration::from_secs(2)),
            "Sobel node was not added"
        );
        tui.send(b"\x1b[15~");
        assert!(
            tui.wait_for("Output path", Duration::from_secs(2)),
            "F5 did not request an output path"
        );
        tui.send(target.to_string_lossy().as_bytes());
        tui.send(b"\r");
        let reported_conflict = tui.wait_for_terminal_text("already", Duration::from_secs(3));
        tui.send(b"q");
        let output = tui.close();
        let text = output_text(&output);

        assert!(output.status.success(), "TUI session failed:\n{text}");
        assert!(
            reported_conflict,
            "existing destination {} was not rejected:\n{text}",
            target.display()
        );
        assert_eq!(
            std::fs::read(sentinel).expect("sentinel should remain readable"),
            expected
        );
        assert!(
            !text.contains("WGPU_BACKEND"),
            "destination conflict must be checked before initializing a GPU backend:\n{text}"
        );
        for restore_sequence in ["\u{1b}[?1049l", "\u{1b}[?25h", "\u{1b}[?1006l"] {
            assert!(
                text.contains(restore_sequence),
                "terminal was not restored after destination conflict"
            );
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn tui_renders_the_current_unsaved_graph_on_metal_and_publishes_a_complete_sequence() {
    let temp = TemporaryDirectory::new("motionforge-tui-render");
    let input_pattern = temp.path().join("input-%06d.png");
    let output_directory = temp.path().join("rendered");
    create_test_sequence(&input_pattern, 4);
    let input = format!("base={}", input_pattern.display());
    let mut tui = InteractiveTui::spawn_with_backend(Some(&input), "metal");
    assert!(
        tui.wait_for("Canvas", Duration::from_secs(3)),
        "canvas did not render"
    );
    tui.send(b"e");
    assert!(
        tui.wait_for("Added", Duration::from_secs(2)),
        "Sobel node was not added"
    );
    tui.send(b"\x1b[15~");
    assert!(
        tui.wait_for("Output path", Duration::from_secs(2)),
        "F5 did not request output"
    );
    tui.send(output_directory.to_string_lossy().as_bytes());
    tui.send(b"\r");
    let started = Instant::now();
    let published = loop {
        let complete = output_directory
            .read_dir()
            .ok()
            .map(|entries| entries.count() == 4)
            .unwrap_or(false);
        if complete {
            break true;
        }
        if started.elapsed() >= Duration::from_secs(30) {
            break false;
        }
        thread::sleep(Duration::from_millis(10));
    };
    if !published {
        let captured = tui
            .captured
            .lock()
            .expect("PTY output capture should remain available")
            .clone();
        let captured = strip_terminal_control(&String::from_utf8_lossy(&captured));
        let mut tail = captured.chars().rev().take(1200).collect::<String>();
        tail = tail.chars().rev().collect();
        tui.send(b"q");
        let output = tui.close();
        panic!(
            "TUI run did not complete; recent terminal bytes reversed:\n{tail}\n{}",
            output_text(&output)
                .lines()
                .last()
                .unwrap_or("no process diagnostics")
        );
    }
    tui.send(b"q");
    let output = tui.close();
    let text = output_text(&output);
    assert!(output.status.success(), "TUI render failed:\n{text}");
    assert!(
        output_directory.is_dir(),
        "successful render must publish its sequence directory"
    );

    let mut inputs = FrameSequence::open_with_format(
        Input::sequence(&input_pattern, FrameRate::new(25, 1).unwrap(), 1),
        PixelFormat::Rgba8,
        None,
    )
    .unwrap();
    let output_pattern = output_directory.join("frame-%06d.png");
    let mut rendered = FrameSequence::open_with_format(
        Input::sequence(&output_pattern, FrameRate::new(25, 1).unwrap(), 1),
        PixelFormat::Rgba8,
        None,
    )
    .unwrap();
    let mut frame_index = 0_u64;
    loop {
        match (
            inputs.next_envelope().unwrap(),
            rendered.next_envelope().unwrap(),
        ) {
            (Some(input), Some(rendered)) => {
                assert_eq!(input.index, frame_index, "input ordering");
                assert_eq!(rendered.index, frame_index, "output ordering");
                assert_eq!(input.pts_seconds, rendered.pts_seconds, "frame timestamp");
                let source = input.packed().unwrap();
                let actual = rendered.packed().unwrap();
                let expected = sobel_rgba8(&source.pixels, 17, 13).unwrap();
                assert_eq!(actual.width, 17);
                assert_eq!(actual.height, 13);
                for (byte_index, (expected, actual)) in
                    expected.iter().zip(&actual.pixels).enumerate()
                {
                    assert!(
                        expected.abs_diff(*actual) <= 2,
                        "frame {frame_index}, byte {byte_index}: expected {expected}, got {actual}"
                    );
                }
                frame_index += 1;
            }
            (None, None) => break,
            _ => panic!("TUI output frame count must match the source"),
        }
    }
    assert_eq!(frame_index, 4);

    let headless_pattern = temp.path().join("headless-%06d.png");
    let input_binding = format!("base={}", input_pattern.display());
    let headless_pattern_arg = headless_pattern.to_string_lossy().into_owned();
    let headless = cli_command()
        .args([
            "-i",
            &input_binding,
            "--fps",
            "25/1",
            "-vf",
            "sobel",
            "-map",
            "[out]",
            "-o",
            &headless_pattern_arg,
        ])
        .env("WGPU_BACKEND", "metal")
        .output()
        .expect("headless CLI should execute the equivalent graph");
    assert!(
        headless.status.success(),
        "headless CLI comparison render failed:\n{}",
        output_text(&headless)
    );
    let mut tui_output = FrameSequence::open_with_format(
        Input::sequence(&output_pattern, FrameRate::new(25, 1).unwrap(), 1),
        PixelFormat::Rgba8,
        None,
    )
    .unwrap();
    let mut headless_output = FrameSequence::open_with_format(
        Input::sequence(&headless_pattern, FrameRate::new(25, 1).unwrap(), 1),
        PixelFormat::Rgba8,
        None,
    )
    .unwrap();
    loop {
        match (
            tui_output.next_envelope().unwrap(),
            headless_output.next_envelope().unwrap(),
        ) {
            (Some(tui), Some(headless)) => {
                assert_eq!(tui.index, headless.index);
                assert_eq!(tui.pts_seconds, headless.pts_seconds);
                assert_eq!(
                    tui.packed().unwrap().pixels,
                    headless.packed().unwrap().pixels
                );
            }
            (None, None) => break,
            _ => panic!("TUI and headless CLI output frame counts differ"),
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn tui_edits_connected_graph_and_reopens_saved_headless_render_equivalent() {
    use fluxen::algorithms::{Gamma, gamma_rgba8};
    use serde_json::json;
    use std::fs;

    let temp = TemporaryDirectory::new("mf-edit");
    create_test_sequence(&temp.path().join("input-%06d.png"), 1);
    let input_image = temp.path().join("input-000001.png");
    let input_binding = format!("base=still:{}", input_image.display());
    let graph_path = temp.path().join("shot.mfg");
    let layout_path = temp.path().join("shot.mfg.ui.json");
    let reopened_graph_path = temp.path().join("copy.mfg");
    let reopened_layout_path = temp.path().join("copy.mfg.ui.json");
    let tui_directory = temp.path().join("tui-output");
    let headless_image = temp.path().join("headless.png");
    let header = json!({
        "schema_version": 1,
        "inputs": ["base"],
        "nodes": [
            {"id": "grade-stable", "output": "graded"},
            {"id": "edges-stable", "output": "view"}
        ],
        "outputs": ["view"]
    });
    let starting_layout = json!({
        "schema_version": 1,
        "node_positions": {
            "grade-stable": {"x": 12.0, "y": 6.0},
            "edges-stable": {"x": 43.0, "y": 13.0}
        },
        "viewport": {"x": 0.0, "y": 0.0, "zoom": 1.0}
    });
    fs::write(
        &graph_path,
        format!("# mforge-document: {header}\n[base]gamma=gamma=1[graded];[graded]sobel[view]"),
    )
    .unwrap();
    fs::write(&layout_path, starting_layout.to_string()).unwrap();

    let short = Duration::from_secs(5);
    let exchange = |tui: &mut InteractiveTui, keys: &[u8], marker: &str| {
        let offset = tui.capture_position();
        tui.send(keys);
        assert!(
            tui.wait_for_terminal_text_since(offset, marker, short),
            "fresh terminal output did not contain {marker:?}: {}",
            strip_terminal_control(&String::from_utf8_lossy(&tui.captured.lock().unwrap()))
        );
    };
    let assert_restored = |output: &Output| {
        let text = output_text(output);
        assert!(output.status.success(), "PTY session failed:\n{text}");
        assert!(
            !text.contains("\u{1b}[?1006h"),
            "keyboard-only mode enabled mouse capture"
        );
        for sequence in ["\u{1b}[?1049l", "\u{1b}[?25h", "\u{1b}[?1006l"] {
            assert!(
                text.contains(sequence),
                "terminal was not restored after editing: {sequence:?}\n{text}"
            );
        }
    };

    let mut editor =
        InteractiveTui::spawn_with_controls(Some(&input_binding), "metal", Some(&graph_path), true);
    assert!(editor.wait_for_terminal_text("Canvas", short));
    exchange(&mut editor, b"i", "gamma settings");
    exchange(&mut editor, b"\x01gamma=gamma=2\r", "settings updated");
    exchange(&mut editor, b"\x1b[C", "Moved grade-stable");
    exchange(&mut editor, b"w", "and canvas layout");

    let saved = fs::read_to_string(&graph_path).expect("read the saved graph document");
    let (metadata, body) = saved.split_once('\n').unwrap();
    let saved_header: serde_json::Value =
        serde_json::from_str(metadata.strip_prefix("# mforge-document: ").unwrap()).unwrap();
    assert_eq!(
        saved_header, header,
        "stable IDs, source names and mapped output"
    );
    assert_eq!(
        body.trim(),
        "[base]gamma=gamma=2[graded];[graded]sobel[view]",
        "nonidentity Gamma edit remains connected to the selected Sobel output"
    );
    let saved_layout: serde_json::Value =
        serde_json::from_slice(&fs::read(&layout_path).unwrap()).unwrap();
    let mut expected_layout = starting_layout;
    expected_layout["node_positions"]["grade-stable"]["x"] = json!(14.0);
    assert_eq!(saved_layout, expected_layout, "only the edited node moved");

    // The incremental repaint can reuse characters from the preceding saved path.
    exchange(&mut editor, b"\x1b[15~", "Output path");
    editor.send(tui_directory.as_os_str().as_encoded_bytes());
    editor.send(b"\r");
    let tui_image = tui_directory.join("frame-000001.png");
    let render_started = Instant::now();
    while !tui_image.is_file() && render_started.elapsed() < Duration::from_secs(30) {
        thread::sleep(Duration::from_millis(10));
    }
    assert!(
        tui_image.is_file(),
        "F5 did not publish the edited graph output: {}",
        strip_terminal_control(&String::from_utf8_lossy(&editor.captured.lock().unwrap()))
    );
    editor.send(b"q");
    assert_restored(&editor.close());
    assert_eq!(fs::read_dir(&tui_directory).unwrap().count(), 1);

    let headless = cli_command()
        .args(["-i", &input_binding, "--filter-complex-file"])
        .arg(&graph_path)
        .arg("-o")
        .arg(&headless_image)
        .env("WGPU_BACKEND", "metal")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start the saved graph headlessly");
    let headless = wait_with_timeout(headless, Duration::from_secs(30));
    assert!(
        headless.status.success(),
        "saved graph failed headlessly:\n{}",
        output_text(&headless)
    );

    let source = image::open(&input_image).unwrap().into_rgba8();
    let from_tui = image::open(tui_image).unwrap().into_rgba8();
    let from_headless = image::open(&headless_image).unwrap().into_rgba8();
    assert_eq!(from_tui.dimensions(), (17, 13));
    assert_eq!(
        from_tui, from_headless,
        "decoded F5 and headless output differ"
    );
    let graded = gamma_rgba8(source.as_raw(), 17, 13, Gamma::new(2.0).unwrap()).unwrap();
    let expected = sobel_rgba8(&graded, 17, 13).unwrap();
    let unedited = sobel_rgba8(source.as_raw(), 17, 13).unwrap();
    assert_ne!(
        expected, unedited,
        "the CPU oracle must distinguish the actual edit"
    );
    for (index, (&observed, expected)) in from_tui.as_raw().iter().zip(expected).enumerate() {
        if index % 4 == 3 {
            assert_eq!(observed, expected, "alpha at pixel {}", index / 4);
        } else {
            assert!(
                observed.abs_diff(expected) <= 3,
                "RGB byte {index}: native {observed}, CPU {expected}"
            );
        }
    }

    let mut reopened = InteractiveTui::spawn_with_controls(
        Some(&input_binding),
        "motionforge-invalid-backend",
        Some(&graph_path),
        true,
    );
    assert!(reopened.wait_for_terminal_text("Canvas", short));
    exchange(&mut reopened, b"v", "validates");
    exchange(&mut reopened, b"S", "Enter save · Esc cancel");
    reopened.send(reopened_graph_path.as_os_str().as_encoded_bytes());
    exchange(&mut reopened, b"\r", "and canvas layout");
    assert_eq!(fs::read_to_string(reopened_graph_path).unwrap(), saved);
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&fs::read(reopened_layout_path).unwrap())
            .unwrap(),
        saved_layout,
        "opening and saving must preserve original node positions and the edit"
    );
    exchange(&mut reopened, b"xv", "DisconnectedInput");
    exchange(&mut reopened, b"c", "Input connected");
    exchange(&mut reopened, b"v", "ready to save/run");
    reopened.send(b"q");
    assert_restored(&reopened.close());
    assert_eq!(fs::read_to_string(graph_path).unwrap(), saved);
}

#[cfg(target_os = "macos")]
#[test]
fn tui_saves_a_sanitized_run_report_only_after_an_explicit_request() {
    let temp = TemporaryDirectory::new("motionforge-tui-run-report");
    let input_pattern = temp.path().join("private-source-canary-%06d.png");
    let output_directory = temp.path().join("private-output-canary");
    let report_path = temp.path().join("run-report.json");
    create_test_sequence(&input_pattern, 1);

    let mut tui = InteractiveTui::spawn_with_backend(None, "metal");
    assert!(
        tui.wait_for_terminal_text("Canvas", Duration::from_secs(5)),
        "blank TUI canvas did not start"
    );
    tui.send(b"i");
    assert!(
        tui.wait_for_terminal_text("Add source LABEL=PATH", Duration::from_secs(2)),
        "input binding modal did not open"
    );
    let input_binding = format!("private-source-canary={}", input_pattern.display());
    tui.send_text(&input_binding);
    tui.send(b"\r");
    thread::sleep(Duration::from_millis(200));
    tui.send(b"e");
    thread::sleep(Duration::from_millis(250));

    tui.send(b"\x1b[15~");
    assert!(
        tui.wait_for_terminal_text("Output path", Duration::from_secs(2)),
        "F5 did not open the run output path modal"
    );
    tui.send_text(&output_directory.to_string_lossy());
    tui.send(b"\r");
    let render_started = Instant::now();
    while !output_directory.is_dir() && render_started.elapsed() < Duration::from_secs(30) {
        thread::sleep(Duration::from_millis(10));
    }
    if !output_directory.is_dir() {
        tui.send(b"q");
        let output = tui.close();
        panic!(
            "render did not publish the requested sequence:\n{}",
            strip_terminal_control(&output_text(&output))
        );
    }
    assert!(
        !report_path.exists(),
        "debug report must not be written before the user explicitly requests it"
    );

    thread::sleep(Duration::from_millis(250));
    tui.send(b"R");
    thread::sleep(Duration::from_millis(350));
    for byte in report_path.to_string_lossy().bytes() {
        tui.send(&[byte]);
        thread::sleep(Duration::from_millis(20));
    }
    let destination_appeared = tui.wait_for_terminal_text("mforge-report-", Duration::from_secs(2));
    tui.send(b"\r");

    let started = Instant::now();
    while !report_path.is_file() && started.elapsed() < Duration::from_secs(5) {
        if tui.wait_for_terminal_text("Report not saved", Duration::from_millis(10)) {
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    if !report_path.is_file() {
        let captured = tui.terminate();
        panic!(
            "explicit report save failed (destination visible: {destination_appeared}); terminal capture:\n{captured}",
        );
    }
    tui.send(b"q");
    let output = tui.close();
    let raw_text = output_text(&output);
    let text = strip_terminal_control(&raw_text);

    assert!(output.status.success(), "TUI report PTY failed:\n{text}");
    assert!(
        report_path.is_file(),
        "explicit report save produced no JSON file"
    );
    let bytes = std::fs::read(&report_path).expect("saved report should be readable");
    let serialized = String::from_utf8(bytes).expect("report JSON should be UTF-8");
    let report: serde_json::Value =
        serde_json::from_str(&serialized).expect("saved report should contain valid JSON");
    assert_eq!(report["status"], "succeeded");
    assert_eq!(report["completed_frames"], 1);
    assert_eq!(report["total_frames"], 1);
    assert_eq!(report["graph"]["input_count"], 1);
    assert_eq!(report["graph"]["node_count"], 1);
    assert_eq!(report["graph"]["operations"], serde_json::json!(["sobel"]));
    for canary in [
        "private-source-canary",
        "private-output-canary",
        input_pattern.to_string_lossy().as_ref(),
        output_directory.to_string_lossy().as_ref(),
    ] {
        assert!(
            !serialized.contains(canary),
            "saved report leaked private path/label canary {canary:?}: {serialized}"
        );
    }
    for restore_sequence in ["\u{1b}[?1049l", "\u{1b}[?25h", "\u{1b}[?1006l"] {
        assert!(
            raw_text.contains(restore_sequence),
            "terminal was not restored after report save:\n{text}"
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
fn tui_previews_the_selected_unsaved_node_and_returns_to_editable_canvas() {
    let temp = TemporaryDirectory::new("motionforge-tui-preview");
    let input_pattern = temp.path().join("input-%06d.png");
    create_test_sequence(&input_pattern, 3);
    let input = format!("base={}", input_pattern.display());
    let mut tui = InteractiveTui::spawn_with_backend(Some(&input), "metal");
    assert!(
        tui.wait_for("Canvas", Duration::from_secs(5)),
        "canvas did not render after preview renderer startup"
    );
    tui.send(b"e");
    let sobel_added = tui.wait_for("Added", Duration::from_secs(2));
    if !sobel_added {
        let captured = tui
            .captured
            .lock()
            .expect("PTY output capture should remain available")
            .clone();
        let captured = strip_terminal_control(&String::from_utf8_lossy(&captured));
        let mut tail = captured.chars().rev().take(1600).collect::<String>();
        tail = tail.chars().rev().collect();
        panic!("unsaved Sobel node was not added; recent output:\n{tail}");
    }
    tui.send(b"p");
    tui.send(b"v");
    let responsive = tui.wait_for("validates", Duration::from_secs(3));
    let viewer_visible = tui.wait_for("Viewer", Duration::from_secs(30));
    tui.send(b"G");
    let frame_prompt = tui.wait_for("Go to frame", Duration::from_secs(3));
    tui.send(b"2\r");
    let jumped = tui.wait_for("0.080s", Duration::from_secs(15));
    tui.send(b"\x1b");
    tui.send(b"n");
    let canvas_editable = tui.wait_for("changed", Duration::from_secs(2));
    tui.send(b"q");
    thread::sleep(Duration::from_millis(250));
    let output = tui.close();
    let raw_text = output_text(&output);
    let text = strip_terminal_control(&raw_text);

    assert!(output.status.success(), "TUI preview PTY failed:\n{text}");
    assert!(
        responsive,
        "TUI input stalled during preview execution:\n{text}"
    );
    assert!(
        viewer_visible,
        "viewer metadata panel was not rendered:\n{text}"
    );
    assert!(
        frame_prompt,
        "Viewer did not open the frame prompt:\n{text}"
    );
    assert!(jumped, "Viewer did not reach the requested frame:\n{text}");
    assert!(
        canvas_editable,
        "Escape did not return to an editable canvas:\n{text}"
    );
    assert!(
        text.contains("frame"),
        "viewer omitted frame metadata:\n{text}"
    );
    for restore_sequence in ["\u{1b}[?1049l", "\u{1b}[?25h", "\u{1b}[?1006l"] {
        assert!(
            raw_text.contains(restore_sequence),
            "terminal was not restored after preview:\n{text}"
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
fn tui_playback_reaches_sequence_eof_and_keeps_the_last_frame() {
    let temp = TemporaryDirectory::new("motionforge-tui-playback");
    let input_pattern = temp.path().join("input-%06d.png");
    create_test_sequence(&input_pattern, 3);
    let input = format!("base={}", input_pattern.display());
    let mut tui = InteractiveTui::spawn_with_backend(Some(&input), "metal");
    assert!(tui.wait_for("Canvas", Duration::from_secs(5)));
    tui.send(b"e");
    assert!(tui.wait_for("Added", Duration::from_secs(3)));
    tui.send(b"p");
    assert!(tui.wait_for("0.000s", Duration::from_secs(10)));
    tui.send(b" ");
    let ended = tui.wait_for("back ende", Duration::from_secs(8));
    tui.send(b"q");
    let output = tui.close();
    let text = output_text(&output);
    assert!(output.status.success(), "{text}");
    assert!(
        ended,
        "playback did not report end of input:\n{}",
        strip_terminal_control(&text)
    );
    assert!(
        text.contains("1006l"),
        "terminal mouse mode was not restored"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn tui_publishes_a_decodable_video_after_finishing_the_encoder() {
    let temp = TemporaryDirectory::new("motionforge-tui-video-render");
    let input_pattern = temp.path().join("input-%06d.png");
    let output_video = temp.path().join("render.mp4");
    create_test_sequence(&input_pattern, 4);
    let input = format!("base={}", input_pattern.display());
    let mut tui = InteractiveTui::spawn_with_backend(Some(&input), "metal");
    assert!(tui.wait_for("Canvas", Duration::from_secs(3)));
    tui.send(b"e");
    assert!(tui.wait_for("Added", Duration::from_secs(2)));
    tui.send(b"\x1b[15~");
    assert!(tui.wait_for("Output path", Duration::from_secs(2)));
    tui.send(output_video.to_string_lossy().as_bytes());
    tui.send(b"\r");

    let started = Instant::now();
    let published = loop {
        if output_video.is_file() {
            break true;
        }
        if started.elapsed() >= Duration::from_secs(30) {
            break false;
        }
        thread::sleep(Duration::from_millis(10));
    };
    assert!(published, "TUI did not publish the video output");
    tui.send(b"q");
    let output = tui.close();
    assert!(
        output.status.success(),
        "TUI render failed:\n{}",
        output_text(&output)
    );
    let codec = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "default=nw=1:nk=1",
        ])
        .arg(&output_video)
        .output()
        .expect("FFprobe is required to identify the encoded video codec");
    assert!(
        codec.status.success(),
        "FFprobe failed to inspect TUI output"
    );
    assert_eq!(
        String::from_utf8_lossy(&codec.stdout).trim(),
        "h264",
        "MP4 Auto output is expected to resolve to H.264 for this quality fixture"
    );

    let mut source = FrameSequence::open_with_format(
        Input::sequence(&input_pattern, FrameRate::new(25, 1).unwrap(), 1),
        PixelFormat::Rgba8,
        None,
    )
    .unwrap();
    let mut decoded =
        FrameSequence::open_with_format(Input::video(&output_video), PixelFormat::Rgba8, None)
            .unwrap();
    let mut frame_count = 0;
    loop {
        match (
            source.next_envelope().unwrap(),
            decoded.next_envelope().unwrap(),
        ) {
            (Some(source), Some(actual)) => {
                assert_eq!(source.index, actual.index, "video frame ordering");
                assert!(
                    (source.pts_seconds - actual.pts_seconds).abs() <= 1.0e-6,
                    "video timestamp drift exceeded 1 microsecond: {} vs {}",
                    source.pts_seconds,
                    actual.pts_seconds
                );
                let expected = sobel_rgba8(&source.packed().unwrap().pixels, 17, 13).unwrap();
                let actual = actual.packed().unwrap();
                assert_eq!((actual.width, actual.height), (17, 13));
                let rgb_error = expected
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(actual.pixels.as_chunks::<4>().0)
                    .map(|(expected, actual)| {
                        (0..3)
                            .map(|channel| expected[channel].abs_diff(actual[channel]) as u64)
                            .sum::<u64>()
                    })
                    .sum::<u64>();
                let rgb_samples = (17 * 13 * 3) as u64;
                let mean_absolute_error = rgb_error as f64 / rgb_samples as f64;
                eprintln!(
                    "video CPU Sobel parity frame {frame_count}: RGB MAE {mean_absolute_error:.3}"
                );
                assert!(
                    mean_absolute_error <= 9.0,
                    "frame {} mean RGB error {mean_absolute_error:.2} exceeded measured lossy-video tolerance",
                    frame_count
                );
                frame_count += 1;
            }
            (None, None) => break,
            _ => panic!("video output must preserve the source frame count"),
        }
    }
    assert_eq!(frame_count, 4, "published video must contain every frame");
}

#[cfg(target_os = "macos")]
#[test]
fn tui_cancels_cooperatively_and_removes_staged_sequence_output() {
    let temp = TemporaryDirectory::new("motionforge-tui-cancel");
    let input_pattern = temp.path().join("input-%06d.png");
    let output_directory = temp.path().join("cancelled-render");
    create_test_sequence(&input_pattern, 10_000);
    let input = format!("base={}", input_pattern.display());
    let mut tui = InteractiveTui::spawn_with_backend(Some(&input), "metal");
    assert!(
        tui.wait_for("Canvas", Duration::from_secs(3)),
        "canvas did not render"
    );
    tui.send(b"e");
    assert!(
        tui.wait_for("Added", Duration::from_secs(2)),
        "Sobel node was not added"
    );
    tui.send(b"\x1b[15~");
    assert!(
        tui.wait_for("Output path", Duration::from_secs(2)),
        "F5 did not request output"
    );
    tui.send(output_directory.to_string_lossy().as_bytes());
    tui.send(b"\r");
    let started = Instant::now();
    let frame_staged = loop {
        let staging_contains_frame = std::fs::read_dir(temp.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .contains("cancelled-render.mforge-")
                    && entry.path().is_dir()
            });
        let staging_contains_frame = staging_contains_frame
            .filter_map(|entry| std::fs::read_dir(entry.path()).ok())
            .any(|entries| entries.count() > 0);
        if staging_contains_frame {
            break true;
        }
        if started.elapsed() >= Duration::from_secs(10) {
            break false;
        }
        thread::sleep(Duration::from_millis(10));
    };
    assert!(
        frame_staged,
        "render worker did not stage its first output frame"
    );
    tui.send(b"\x1b[17~");
    assert!(
        tui.wait_for("cancel", Duration::from_secs(30)),
        "render was not cancelled"
    );
    tui.send(b"q");
    let output = tui.close();
    let text = output_text(&output);
    let visible = strip_terminal_control(&text);
    assert!(
        output.status.success(),
        "cancelled TUI session failed:\n{text}"
    );
    assert!(
        visible.contains("Render cancelled"),
        "active-run cancellation should be acknowledged in the TUI output"
    );
    assert!(
        !output_directory.exists(),
        "cancelled sequence must not be published"
    );
    let staging = std::fs::read_dir(temp.path())
        .unwrap()
        .filter_map(Result::ok)
        .any(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .contains("cancelled-render.mforge-")
        });
    assert!(!staging, "cancelled run left a staging directory behind");
    for restore_sequence in ["\u{1b}[?1049l", "\u{1b}[?25h", "\u{1b}[?1006l"] {
        assert!(
            text.contains(restore_sequence),
            "terminal was not restored after cancel"
        );
    }
}
