#![cfg(feature = "media")]

use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Output as CommandOutput, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::{Duration, Instant},
};

use motionforge::algorithms::{Blend, BlendMode, Exposure, blend_rgba8, exposure_rgba8};
use motionforge::graph::BlendMaskFit;
use motionforge::io::{FrameDecoder, FrameRate, FrameSequence, FrameStream, Input, PixelFormat};
use motionforge::{GaussianBlur, blur_rgba8, sobel_rgba8};

static TEST_DIRECTORY_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TestDirectory(PathBuf);

impl TestDirectory {
    fn new() -> Self {
        let nonce = TEST_DIRECTORY_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "motionforge-cli-filtergraph-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("temporary test directory should be created");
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

fn run_mforge(arguments: &[&str]) -> CommandOutput {
    Command::new(env!("CARGO_BIN_EXE_mforge"))
        .args(arguments)
        .env("WGPU_BACKEND", "metal")
        .output()
        .expect("mforge process should start")
}

#[cfg(target_os = "macos")]
fn edit_graph_in_tui(graph_path: &Path, input_pattern: &Path) -> CommandOutput {
    let input_binding = format!("base={}", input_pattern.display());
    let mut child = Command::new("script")
        .args([
            "-q",
            "/dev/null",
            "/bin/sh",
            "-c",
            "stty rows 30 columns 110; exec \"$1\" tui \"$2\" -i \"$3\"",
            "sh",
            env!("CARGO_BIN_EXE_mforge"),
            graph_path.to_string_lossy().as_ref(),
            &input_binding,
        ])
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("macOS script should create a pseudo-terminal");
    let mut stdin = child.stdin.take().expect("script stdin should be piped");
    thread::sleep(Duration::from_millis(250));
    stdin.write_all(b"n").expect("TUI should add a node");
    thread::sleep(Duration::from_millis(100));
    stdin.write_all(b"w").expect("TUI should save the graph");
    thread::sleep(Duration::from_millis(150));
    stdin
        .write_all(b"q")
        .expect("TUI should receive the quit key");
    drop(stdin);

    let started = Instant::now();
    loop {
        if child
            .try_wait()
            .expect("TUI process status should be readable")
            .is_some()
        {
            return child
                .wait_with_output()
                .expect("TUI process output should be collected");
        }
        if started.elapsed() >= Duration::from_secs(5) {
            let _ = child.kill();
            let output = child
                .wait_with_output()
                .expect("timed out TUI output should be collected");
            panic!(
                "TUI did not exit within five seconds:\n{}",
                output_text(&output)
            );
        }
        thread::sleep(Duration::from_millis(10));
    }
}

fn output_text(output: &CommandOutput) -> String {
    format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn skip_if_gpu_unavailable(output: &CommandOutput, test_name: &str) -> bool {
    let text = output_text(output);
    let adapter_unavailable = text
        .to_ascii_lowercase()
        .contains("failed to acquire a gpu adapter:");
    if adapter_unavailable && std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        eprintln!("SKIP {test_name}: Metal adapter unavailable: {text}");
        return true;
    }
    false
}

fn sequence(pattern: &Path) -> FrameSequence {
    // PNG sequences contain no timestamps; the CLI declares 4 fps for this graph input.
    FrameSequence::open_with_format(
        Input::sequence(pattern, FrameRate::new(4, 1).unwrap(), 1),
        PixelFormat::Rgba8,
        None,
    )
    .expect("PNG sequence should decode through MotionForge IO")
}

fn create_odd_sized_input_sequence(pattern: &Path) {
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
            "4",
            "-i",
            "pipe:0",
            "-frames:v",
            "4",
            "-start_number",
            "1",
        ])
        .arg(pattern)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("FFmpeg CLI is required to create the PNG sequence fixture");
    let mut stdin = child.stdin.take().expect("FFmpeg stdin should be piped");
    for index in 0..4_u64 {
        let mut pixels = Vec::with_capacity(17 * 13 * 4);
        for y in 0..13_u32 {
            for x in 0..17_u32 {
                let impulse = x == 8 && y == 6;
                pixels.extend_from_slice(&[
                    if impulse {
                        255
                    } else {
                        (x * 11 + y * 3 + index as u32 * 31) as u8
                    },
                    (x * 5 + y * 17 + index as u32 * 23) as u8,
                    (x * 19 + y * 7 + index as u32 * 13) as u8,
                    255,
                ]);
            }
        }
        stdin
            .write_all(&pixels)
            .expect("FFmpeg should accept each deterministic source frame");
    }
    drop(stdin);
    let output = child
        .wait_with_output()
        .expect("FFmpeg fixture process should finish");
    assert!(
        output.status.success(),
        "FFmpeg should encode the input PNG sequence: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn still_graph_writes_one_png_with_pixels_matching_exposure_reference() {
    let temp = TestDirectory::new();
    let source_path = temp.path().join("source.png");
    let output_path = temp.path().join("result.png");
    let source_pixels = (0..17 * 13)
        .flat_map(|index| [index as u8, (index * 3) as u8, (index * 7) as u8, 255])
        .collect::<Vec<_>>();
    image::save_buffer(
        &source_path,
        &source_pixels,
        17,
        13,
        image::ColorType::Rgba8,
    )
    .expect("PNG source should be written");

    let source = source_path.to_string_lossy().into_owned();
    let output = output_path.to_string_lossy().into_owned();
    let result = run_mforge(&[
        "-i",
        &format!("base=still:{source}"),
        "-vf",
        "exposure=stops=0.5",
        "-o",
        &output,
    ]);
    if skip_if_gpu_unavailable(&result, "Still PNG filtergraph output") {
        return;
    }
    assert!(
        result.status.success(),
        "still PNG graph output failed:\n{}",
        output_text(&result)
    );

    let mut decoded = FrameDecoder::open(Input::video(&output_path))
        .expect("written PNG should decode as an image stream");
    let actual = decoded
        .next_envelope()
        .expect("PNG should decode")
        .expect("still output should contain exactly one frame")
        .into_packed()
        .expect("decoded output should be packed RGBA8");
    assert_eq!((actual.width, actual.height), (17, 13));
    let expected = exposure_rgba8(
        &source_pixels,
        17,
        13,
        Exposure::new(0.5).expect("fixture exposure is valid"),
    )
    .expect("CPU reference should accept the fixture");
    assert_eq!(actual.pixels, expected, "decoded still PNG pixels");
    assert!(
        decoded
            .next_envelope()
            .expect("decoder should remain healthy")
            .is_none(),
        "still image output must contain one frame"
    );
}

#[test]
fn multi_frame_graph_cannot_publish_a_single_png() {
    let temp = TestDirectory::new();
    let source_pattern = temp.path().join("source-%03d.png");
    let output_path = temp.path().join("result.png");
    create_odd_sized_input_sequence(&source_pattern);

    let input = source_pattern.to_string_lossy().into_owned();
    let output = output_path.to_string_lossy().into_owned();
    let result = run_mforge(&[
        "-i",
        &format!("base={input}"),
        "-vf",
        "exposure=stops=0.5",
        "-o",
        &output,
    ]);
    if skip_if_gpu_unavailable(&result, "Multi-frame still PNG rejection") {
        return;
    }
    assert!(
        !result.status.success(),
        "multi-frame output to a single PNG should fail:\n{}",
        output_text(&result)
    );
    assert!(
        output_text(&result).contains("MultipleFramesForImageOutput"),
        "failure should explain the cardinality contract:\n{}",
        output_text(&result)
    );
    assert!(
        !output_path.exists(),
        "failed image output must not publish a partial destination"
    );
}

#[test]
fn still_png_output_does_not_replace_an_existing_destination() {
    let temp = TestDirectory::new();
    let output_path = temp.path().join("existing.png");
    let original = b"preserve this destination";
    fs::write(&output_path, original).expect("existing output fixture should be created");

    let missing_input = temp.path().join("does-not-exist.png");
    let output = output_path.to_string_lossy().into_owned();
    let result = run_mforge(&[
        "-i",
        &format!("base=still:{}", missing_input.display()),
        "-vf",
        "exposure=stops=0.5",
        "-o",
        &output,
    ]);
    assert!(!result.status.success());
    assert!(
        output_text(&result).contains("still-image output destination"),
        "existing PNG should fail preflight before input decoding:\n{}",
        output_text(&result)
    );
    assert_eq!(fs::read(&output_path).unwrap(), original);
}

#[test]
fn overwrite_replaces_an_existing_still_png_with_exact_exposure_pixels() {
    let temp = TestDirectory::new();
    let source = temp.path().join("source.png");
    let output = temp.path().join("result.png");
    let source_pixels = (0..17 * 13)
        .flat_map(|index| {
            [
                (index * 3) as u8,
                (index * 7) as u8,
                (index * 11) as u8,
                [0, 37, 127, 255][index as usize % 4],
            ]
        })
        .collect::<Vec<_>>();
    image::save_buffer(&source, &source_pixels, 17, 13, image::ColorType::Rgba8).unwrap();
    image::save_buffer(&output, &[90, 30, 12, 159], 1, 1, image::ColorType::Rgba8).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&output, fs::Permissions::from_mode(0o600)).unwrap();
    }
    let original = fs::read(&output).unwrap();

    let result = run_mforge(&[
        "--overwrite",
        "-i",
        &format!("base=still:{}", source.display()),
        "-vf",
        "exposure=stops=1",
        "-o",
        output.to_str().unwrap(),
    ]);
    if skip_if_gpu_unavailable(&result, "Explicit still PNG replacement") {
        return;
    }
    assert!(result.status.success(), "{}", output_text(&result));
    assert_ne!(fs::read(&output).unwrap(), original);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            fs::metadata(&output).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    let actual = image::open(&output).unwrap().into_rgba8();
    assert_eq!(actual.dimensions(), (17, 13));
    for (index, (actual, source)) in actual
        .as_raw()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(source_pixels.as_chunks::<4>().0)
        .enumerate()
    {
        // One exposure stop doubles the encoded RGB byte and leaves alpha unchanged.
        assert_eq!(
            *actual,
            [
                source[0].saturating_mul(2),
                source[1].saturating_mul(2),
                source[2].saturating_mul(2),
                source[3],
            ],
            "replacement PNG pixel {index}"
        );
    }
    assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 2);
}

#[test]
fn overwrite_keeps_an_existing_png_when_render_produces_multiple_frames() {
    let temp = TestDirectory::new();
    let pattern = temp.path().join("source-%03d.png");
    let output = temp.path().join("result.png");
    create_odd_sized_input_sequence(&pattern);
    image::save_buffer(&output, &[90, 30, 12, 159], 1, 1, image::ColorType::Rgba8).unwrap();
    let original = fs::read(&output).unwrap();

    let result = run_mforge(&[
        "--overwrite",
        "-i",
        &format!("base={}", pattern.display()),
        "-r",
        "4/1",
        "-vf",
        "exposure=stops=1",
        "-o",
        output.to_str().unwrap(),
    ]);
    if skip_if_gpu_unavailable(&result, "Explicit still PNG replacement rollback") {
        return;
    }
    assert!(!result.status.success());
    assert_eq!(fs::read(&output).unwrap(), original);
    assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 5);
    assert!(
        output_text(&result).contains("MultipleFramesForImageOutput"),
        "replacement should fail on the second rendered frame:\n{}",
        output_text(&result)
    );
}

#[cfg(unix)]
#[test]
fn overwrite_refuses_a_hard_link_to_the_graph_input() {
    use std::os::unix::fs::MetadataExt;

    let temp = TestDirectory::new();
    let source = temp.path().join("source.png");
    let output = temp.path().join("linked-output.png");
    image::save_buffer(&source, &[42, 52, 63, 119], 1, 1, image::ColorType::Rgba8).unwrap();
    fs::hard_link(&source, &output).unwrap();
    let original = fs::read(&source).unwrap();
    let metadata = fs::metadata(&source).unwrap();

    let result = Command::new(env!("CARGO_BIN_EXE_mforge"))
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .args([
            "--overwrite",
            "-i",
            &format!("base=still:{}", source.display()),
            "-vf",
            "exposure=stops=1",
            "-o",
        ])
        .arg(&output)
        .output()
        .expect("run hard-linked overwrite preflight");

    assert!(!result.status.success());
    for path in [&source, &output] {
        assert_eq!(fs::read(path).unwrap(), original);
        let current = fs::metadata(path).unwrap();
        assert_eq!(
            (current.dev(), current.ino()),
            (metadata.dev(), metadata.ino())
        );
    }
    assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 2);
    let diagnostic = output_text(&result).to_ascii_lowercase();
    assert!(
        diagnostic.contains("input")
            && ["alias", "overlap", "same"]
                .iter()
                .any(|reason| diagnostic.contains(reason)),
        "input alias must fail before GPU setup:\n{}",
        output_text(&result)
    );
}

#[cfg(target_os = "macos")]
#[test]
fn overwrite_refuses_a_case_alias_in_a_numbered_input() {
    let temp = TestDirectory::new();
    for (index, (pattern, file)) in [
        ("SOURCE-%03d.png", "source-001.png"),
        ("SOURCE2%03d9.png", "source20029.png"),
    ]
    .into_iter()
    .enumerate()
    {
        let frame = temp.path().join(file);
        image::save_buffer(&frame, &[46, 52, 62, 255], 1, 1, image::ColorType::Rgba8).unwrap();
        if !temp.path().join(file.to_ascii_uppercase()).is_file() {
            eprintln!("SKIP case-alias regression: fixture volume is case-sensitive");
            return;
        }
        let original = fs::read(&frame).unwrap();
        let result = Command::new(env!("CARGO_BIN_EXE_mforge"))
            .env("WGPU_BACKEND", "motionforge-invalid-backend")
            .current_dir(temp.path())
            .args([
                "--overwrite",
                "-i",
                &format!("base={pattern}"),
                "-vf",
                "exposure=stops=1",
                "-o",
                file,
            ])
            .output()
            .expect("run case-insensitive numbered input overwrite preflight");

        assert!(!result.status.success());
        assert_eq!(fs::read(&frame).unwrap(), original);
        assert_eq!(fs::read_dir(temp.path()).unwrap().count(), index + 1);
        assert!(
            output_text(&result).contains("overwrite destination aliases input"),
            "{pattern}: {}",
            output_text(&result)
        );
    }
}

#[test]
fn overwrite_fanout_replaces_one_still_png_and_creates_the_other() {
    let temp = TestDirectory::new();
    let source = temp.path().join("source.png");
    let occupied = temp.path().join("occupied.png");
    let fresh = temp.path().join("fresh.png");
    let source_pixel = [27, 105, 195, 37];
    let source_pixels = source_pixel.repeat(17 * 13);
    image::save_buffer(&source, &source_pixels, 17, 13, image::ColorType::Rgba8).unwrap();
    image::save_buffer(&occupied, &[90, 30, 12, 159], 1, 1, image::ColorType::Rgba8).unwrap();
    let previous = fs::read(&occupied).unwrap();
    let source_bytes = fs::read(&source).unwrap();
    assert!(!fresh.exists());

    let result = run_mforge(&[
        "--overwrite",
        "-i",
        &format!("base=still:{}", source.display()),
        "--filter-complex",
        "[base]exposure=stops=1[treated];[base]exposure=stops=0[identity]",
        "--map",
        "[treated]",
        "-o",
        occupied.to_str().unwrap(),
        "--map",
        "[identity]",
        "-o",
        fresh.to_str().unwrap(),
    ]);
    if skip_if_gpu_unavailable(&result, "Explicit still PNG fanout overwrite") {
        return;
    }
    assert!(result.status.success(), "{}", output_text(&result));

    // A one-stop exposure doubles RGB up to 255 while preserving alpha.
    let brighter = [54, 210, 255, 37];
    for (path, expected) in [(&occupied, brighter), (&fresh, source_pixel)] {
        let actual = image::open(path).unwrap().into_rgba8();
        assert_eq!(actual.dimensions(), (17, 13), "{}", path.display());
        assert!(
            actual.pixels().all(|pixel| pixel.0 == expected),
            "unexpected decoded pixels in {}",
            path.display()
        );
    }
    assert_ne!(fs::read(&occupied).unwrap(), previous);
    assert_eq!(fs::read(&source).unwrap(), source_bytes);
    assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 3);
}

#[test]
fn overwrite_fanout_refuses_two_paths_to_the_same_output() {
    let temp = TestDirectory::new();
    let missing = temp.path().join("missing.png");
    let occupied = temp.path().join("occupied.png");
    let child = temp.path().join("child");
    fs::create_dir(&child).unwrap();
    let alias = child.join("../occupied.png");
    let previous = b"one occupied destination";
    fs::write(&occupied, previous).unwrap();

    let result = Command::new(env!("CARGO_BIN_EXE_mforge"))
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .args([
            "--overwrite",
            "-i",
            &format!("base=still:{}", missing.display()),
            "--filter-complex",
            "[base]exposure=stops=1[first];[base]exposure=stops=0[second]",
            "--map",
            "[first]",
            "-o",
        ])
        .arg(&occupied)
        .args(["--map", "[second]", "-o"])
        .arg(&alias)
        .output()
        .expect("run duplicate output preflight");

    assert!(!result.status.success());
    assert_eq!(fs::read(&occupied).unwrap(), previous);
    assert_eq!(fs::read(&alias).unwrap(), previous);
    assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 2);
    assert_eq!(fs::read_dir(&child).unwrap().count(), 0);
    let diagnostic = output_text(&result).to_ascii_lowercase();
    assert!(
        diagnostic.contains("output")
            && ["alias", "overlap", "duplicate", "same"]
                .into_iter()
                .any(|reason| diagnostic.contains(reason)),
        "duplicate destinations must fail before input or GPU setup:\n{}",
        output_text(&result)
    );
}

#[test]
fn still_png_encoding_without_ffmpeg_on_path_preserves_rgba_and_color_tags() {
    let temp = TestDirectory::new();
    let empty_path = temp.path().join("empty-path");
    let source = temp.path().join("source.png");
    let output = temp.path().join("result.png");
    fs::create_dir(&empty_path).expect("isolated executable search path should exist");
    let pixels = (0..17 * 13)
        .flat_map(|index| {
            [
                (index * 19 + 23) as u8,
                (index * 7 + 53) as u8,
                (index * 37 + 81) as u8,
                [0, 1, 64, 129, 254, 255][index % 6],
            ]
        })
        .collect::<Vec<_>>();
    image::save_buffer(&source, &pixels, 17, 13, image::ColorType::Rgba8)
        .expect("odd-sized straight-alpha source should be written");

    let run_without_ffmpeg = |input: &str, destination: &Path| {
        Command::new(env!("CARGO_BIN_EXE_mforge"))
            .args(["-i", input, "-vf", "exposure=stops=0"])
            .arg("-o")
            .arg(destination)
            .env("WGPU_BACKEND", "metal")
            .env("PATH", &empty_path)
            .output()
            .expect("mforge should start by absolute path")
    };
    let still_input = format!("base=still:{}", source.display());
    let result = run_without_ffmpeg(&still_input, &output);
    if skip_if_gpu_unavailable(&result, "Still PNG output without FFmpeg executable") {
        return;
    }
    assert!(
        result.status.success(),
        "still PNG encoding should succeed without an ffmpeg executable on PATH:\n{}",
        output_text(&result)
    );
    let decoded = image::open(&output)
        .expect("independent PNG reader should decode the artifact")
        .into_rgba8();
    assert_eq!(decoded.dimensions(), (17, 13));
    assert_eq!(
        decoded.as_raw(),
        &pixels,
        "RGBA8 including hidden RGB and alpha"
    );

    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt,color_range,color_space,color_transfer,color_primaries",
            "-of",
            "json",
        ])
        .arg(&output)
        .output()
        .expect("ffprobe should run from the parent process's normal PATH");
    assert!(
        probe.status.success(),
        "ffprobe failed: {}",
        output_text(&probe)
    );
    let metadata: serde_json::Value =
        serde_json::from_slice(&probe.stdout).expect("ffprobe should emit stream metadata JSON");
    assert_eq!(
        metadata["streams"],
        serde_json::json!([{
            "codec_name": "png",
            "pix_fmt": "rgba",
            "color_range": "pc",
            "color_space": "gbr",
            "color_transfer": "bt709",
            "color_primaries": "bt709"
        }]),
        "PNG should preserve the full-range RGB and Rec.709 tags of the FFmpeg writer"
    );

    let original = fs::read(&output).expect("published result should be readable");
    let occupied = run_without_ffmpeg(&still_input, &output);
    assert!(!occupied.status.success());
    assert!(output_text(&occupied).contains("already exists"));
    assert_eq!(fs::read(&output).unwrap(), original);

    let first = temp.path().join("source-001.png");
    let second = temp.path().join("source-002.png");
    fs::copy(&source, &first).unwrap();
    fs::copy(&source, &second).unwrap();
    let partial = temp.path().join("partial.png");
    let result = run_without_ffmpeg(
        &format!("base={}", temp.path().join("source-%03d.png").display()),
        &partial,
    );
    assert!(!result.status.success());
    assert!(
        output_text(&result).contains("MultipleFramesForImageOutput"),
        "the second frame should fail with a typed cardinality error:\n{}",
        output_text(&result)
    );
    assert!(
        !partial.exists(),
        "a failed render must never publish its staging file"
    );
    let files = [empty_path, source, output, first, second];
    for entry in fs::read_dir(temp.path()).expect("temporary output listing should be readable") {
        let path = entry.unwrap().path();
        assert!(
            files.contains(&path),
            "unexpected surviving stage: {path:?}"
        );
    }
}

fn assert_matches_blur_oracle(expected: &[u8], actual: &[u8], frame_index: u64) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "frame {frame_index} byte length"
    );
    for (byte_index, (expected, actual)) in expected.iter().zip(actual).enumerate() {
        let error = expected.abs_diff(*actual);
        assert!(
            error <= 2,
            "frame {frame_index}, byte {byte_index}: expected {expected}, got {actual}, error {error} exceeds the documented RGBA8 blur tolerance of 2"
        );
    }
}

fn assert_matches_sobel_oracle(expected: &[u8], actual: &[u8], frame_index: u64) -> (u8, usize) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "frame {frame_index} byte length"
    );
    let mut maximum_error = 0_u8;
    let mut bad_pixels = 0_usize;
    let (expected_pixels, _) = expected.as_chunks::<4>();
    let (actual_pixels, _) = actual.as_chunks::<4>();
    for (expected_pixel, actual_pixel) in expected_pixels.iter().zip(actual_pixels) {
        let pixel_error = expected_pixel
            .iter()
            .zip(actual_pixel)
            .map(|(expected, actual)| expected.abs_diff(*actual))
            .max()
            .unwrap_or(0);
        maximum_error = maximum_error.max(pixel_error);
        if pixel_error > 2 {
            bad_pixels += 1;
        }
    }
    let pixel_count = expected.len() / 4;
    assert!(
        maximum_error <= 2,
        "frame {frame_index}: Sobel max byte error {maximum_error} exceeds 2"
    );
    assert!(
        bad_pixels * 1000 <= pixel_count,
        "frame {frame_index}: {bad_pixels}/{pixel_count} Sobel pixels exceed 2 byte levels, over the 0.1% limit"
    );
    (maximum_error, bad_pixels)
}

#[test]
fn executes_blur_filtergraph_on_numbered_png_sequence_and_writes_ordered_pixels() {
    let temp = TestDirectory::new();
    let input_pattern = temp.path().join("source-%03d.png");
    let output_pattern = temp.path().join("processed-%03d.png");
    create_odd_sized_input_sequence(&input_pattern);
    let input_pattern_arg = input_pattern.to_string_lossy().into_owned();
    let output_pattern_arg = output_pattern.to_string_lossy().into_owned();

    let output = run_mforge(&[
        "-i",
        &format!("base={input_pattern_arg}"),
        "--fps",
        "4/1",
        "-vf",
        "blur=radius=3:sigma=1.2",
        "-map",
        "[out]",
        "-o",
        &output_pattern_arg,
    ]);
    if skip_if_gpu_unavailable(&output, "blur filtergraph PNG sequence") {
        return;
    }
    let text = output_text(&output);
    assert!(
        output.status.success(),
        "blur filtergraph invocation failed:\n{text}"
    );

    let blur = GaussianBlur::new(3, 1.2).unwrap();
    let mut inputs = sequence(&input_pattern);
    let mut outputs = sequence(&output_pattern);
    let interpreted_rate = FrameRate::new(4, 1).unwrap();
    assert_eq!(inputs.frame_rate(), Some(interpreted_rate));
    assert_eq!(outputs.frame_rate(), Some(interpreted_rate));
    let mut frame_index = 0_u64;
    loop {
        let input = inputs.next_envelope().expect("input frame should decode");
        let processed = outputs.next_envelope().expect("output frame should decode");
        let (input, processed) = match (input, processed) {
            (Some(input), Some(processed)) => (input, processed),
            (None, None) => break,
            _ => panic!(
                "CLI output sequence length must match source order and count at frame {frame_index}"
            ),
        };
        assert_eq!(input.index, frame_index, "source frame ordering");
        assert_eq!(processed.index, frame_index, "output frame ordering");
        let expected_timestamp = frame_index as f64 / 4.0;
        assert!(
            (input.pts_seconds - expected_timestamp).abs() < 1.0e-9,
            "source frame {frame_index} timestamp should follow the declared 4 fps interpretation: {}",
            input.pts_seconds
        );
        assert!(
            (processed.pts_seconds - expected_timestamp).abs() < 1.0e-9,
            "output frame {frame_index} timestamp should follow the declared 4 fps interpretation: {}",
            processed.pts_seconds
        );
        let source = input.packed().unwrap();
        let actual = processed.packed().unwrap();
        assert_eq!(
            (actual.width, actual.height),
            (source.width, source.height),
            "frame {frame_index} dimensions"
        );
        let expected = blur_rgba8(&source.pixels, source.width, source.height, blur)
            .expect("CPU blur reference should accept the decoded source");
        assert_matches_blur_oracle(&expected, &actual.pixels, frame_index);
        frame_index += 1;
    }
    assert_eq!(frame_index, 4, "the source fixture has four frames");
    assert!(
        output_pattern.with_file_name("processed-001.png").is_file(),
        "CLI must create the first numbered PNG artifact"
    );
    assert!(
        output_pattern.with_file_name("processed-004.png").is_file(),
        "CLI must create the final numbered PNG artifact"
    );

    let document_path = temp.path().join("blur.mfg");
    fs::write(
        &document_path,
        "# mforge-document: {\"schema_version\":1,\"inputs\":[\"base\"],\"nodes\":[{\"id\":\"blur-node\",\"output\":\"out\"}],\"outputs\":[\"out\"]}\n[base]blur=radius=3:sigma=1.2[out]\n",
    )
    .unwrap();
    assert!(
        document_path.is_file(),
        "graph document fixture should remain available before subprocess execution"
    );
    let document_output_pattern = temp.path().join("document-%03d.png");
    let document_pattern_arg = document_output_pattern.to_string_lossy().into_owned();
    let document_path_arg = document_path.to_string_lossy().into_owned();
    let document_run = run_mforge(&[
        "--filter-complex-file",
        &document_path_arg,
        "-i",
        &format!("base={input_pattern_arg}"),
        "--fps",
        "4/1",
        "-o",
        &document_pattern_arg,
    ]);
    assert!(
        document_run.status.success(),
        "saved graph document execution failed:\n{}",
        output_text(&document_run)
    );
    let mut inline = sequence(&output_pattern);
    let mut loaded = sequence(&document_output_pattern);
    let mut compared_frames = 0;
    loop {
        match (
            inline.next_envelope().unwrap(),
            loaded.next_envelope().unwrap(),
        ) {
            (Some(inline_frame), Some(loaded_frame)) => {
                assert_eq!(inline_frame.index, loaded_frame.index);
                assert_eq!(inline_frame.pts_seconds, loaded_frame.pts_seconds);
                assert_eq!(
                    inline_frame.packed().unwrap().pixels,
                    loaded_frame.packed().unwrap().pixels,
                    "loading the saved graph must preserve rendered pixels for frame {compared_frames}"
                );
                compared_frames += 1;
            }
            (None, None) => break,
            _ => panic!("saved graph output frame count differs from inline execution"),
        }
    }
    assert_eq!(compared_frames, 4);
}

#[cfg(target_os = "macos")]
#[test]
fn tui_saved_graph_executes_headlessly_with_gpu_pixel_and_timeline_parity() {
    let temp = TestDirectory::new();
    let input_pattern = temp.path().join("tui-source-%03d.png");
    let graph_path = temp.path().join("tui-saved.mfg");
    let output_pattern = temp.path().join("tui-rendered-%03d.png");
    create_odd_sized_input_sequence(&input_pattern);
    fs::write(
        &graph_path,
        "# mforge-document: {\"schema_version\":1,\"inputs\":[\"base\"],\"nodes\":[{\"id\":\"sobel-node\",\"output\":\"edges\"}],\"outputs\":[\"edges\"]}\n[base]sobel[edges]\n",
    )
    .expect("initial graph document should be writable");

    let tui = edit_graph_in_tui(&graph_path, &input_pattern);
    let tui_text = output_text(&tui);
    assert!(tui.status.success(), "TUI save failed:\n{tui_text}");
    assert!(graph_path.is_file(), "TUI should save the graph document");
    assert!(
        graph_path.with_file_name("tui-saved.mfg.ui.json").is_file(),
        "TUI should save the paired canvas sidecar"
    );
    let saved_graph = fs::read_to_string(&graph_path).unwrap();
    assert!(
        saved_graph.contains("blur=radius=3:sigma=1.2"),
        "the TUI node edit must be present in the saved graph: {saved_graph}"
    );
    assert!(
        !tui_text.contains("motionforge-invalid-backend"),
        "editing and saving a graph must not initialize a GPU"
    );

    let graph_path_arg = graph_path.to_string_lossy().into_owned();
    let input_pattern_arg = input_pattern.to_string_lossy().into_owned();
    let output_pattern_arg = output_pattern.to_string_lossy().into_owned();
    let rendered = run_mforge(&[
        "--filter-complex-file",
        &graph_path_arg,
        "-i",
        &format!("base={input_pattern_arg}"),
        "--fps",
        "4/1",
        "-o",
        &output_pattern_arg,
    ]);
    if skip_if_gpu_unavailable(&rendered, "TUI-saved graph headless Metal execution") {
        return;
    }
    assert!(
        rendered.status.success(),
        "headless execution of the TUI-saved graph failed:\n{}",
        output_text(&rendered)
    );

    let mut inputs = sequence(&input_pattern);
    let mut outputs = sequence(&output_pattern);
    let mut frame_index = 0_u64;
    loop {
        match (
            inputs.next_envelope().unwrap(),
            outputs.next_envelope().unwrap(),
        ) {
            (Some(input), Some(output)) => {
                assert_eq!(input.index, frame_index, "source frame order");
                assert_eq!(output.index, frame_index, "rendered frame order");
                let timestamp = frame_index as f64 / 4.0;
                assert!((input.pts_seconds - timestamp).abs() < 1.0e-9);
                assert!((output.pts_seconds - timestamp).abs() < 1.0e-9);
                let source = input.packed().unwrap();
                let actual = output.packed().unwrap();
                assert_eq!((actual.width, actual.height), (17, 13));
                let expected = sobel_rgba8(&source.pixels, 17, 13).unwrap();
                assert_matches_blur_oracle(&expected, &actual.pixels, frame_index);
                frame_index += 1;
            }
            (None, None) => break,
            _ => panic!("TUI-saved graph output frame count must match its source"),
        }
    }
    assert_eq!(frame_index, 4);
    assert!(
        output_pattern
            .with_file_name("tui-rendered-001.png")
            .is_file()
    );
    assert!(
        output_pattern
            .with_file_name("tui-rendered-004.png")
            .is_file()
    );
}

#[test]
fn shared_sequence_collision_preserves_graph_outputs_and_removes_staging() {
    let (temp, input_pattern, output_pattern) = shared_sequence_collision_fixture();
    let result = run_mforge(&[
        "-i",
        &format!("base={}", input_pattern.display()),
        "-r",
        "4/1",
        "-vf",
        "exposure=stops=1",
        "-o",
        output_pattern.to_str().unwrap(),
    ]);
    if skip_if_gpu_unavailable(&result, "Shared ordinary graph sequence collision") {
        return;
    }
    assert_shared_sequence_collision(&temp, &result);
}

#[test]
fn shared_sequence_collision_preserves_legacy_outputs_and_removes_staging() {
    let (temp, input_pattern, output_pattern) = shared_sequence_collision_fixture();
    let cache_stem = input_pattern.with_file_name("legacy-cache");
    let result = run_mforge(&[
        "sequence",
        input_pattern.to_str().unwrap(),
        "4/1",
        "1",
        cache_stem.to_str().unwrap(),
        "--output",
        output_pattern.to_str().unwrap(),
    ]);
    assert_shared_sequence_collision(&temp, &result);
}

fn shared_sequence_collision_fixture() -> (TestDirectory, PathBuf, PathBuf) {
    let temp = TestDirectory::new();
    let input = temp.path().join("input");
    let shared = temp.path().join("shared");
    fs::create_dir(&input).unwrap();
    fs::create_dir(&shared).unwrap();
    fs::write(shared.join("frame-002.png"), b"pre-existing numbered frame").unwrap();
    fs::write(shared.join("keep.txt"), b"unrelated shared file").unwrap();
    let input_pattern = input.join("source-%03d.png");
    create_odd_sized_input_sequence(&input_pattern);
    (temp, input_pattern, shared.join("frame-%03d.png"))
}

fn assert_shared_sequence_collision(temp: &TestDirectory, result: &CommandOutput) {
    let shared = temp.path().join("shared");
    assert!(
        fs::read(shared.join("frame-002.png")).unwrap() == b"pre-existing numbered frame",
        "unexpected replacement of the occupied frame:\n{}",
        output_text(result)
    );
    assert_eq!(
        fs::read(shared.join("keep.txt")).unwrap(),
        b"unrelated shared file"
    );
    assert!(
        !shared.join("frame-001.png").exists(),
        "frame one must be rolled back when frame two is occupied"
    );
    assert_eq!(fs::read_dir(&shared).unwrap().count(), 2);
    assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 2);
    assert!(!result.status.success());
    let diagnostic = output_text(result).to_ascii_lowercase();
    assert!(
        diagnostic.contains("frame-002.png")
            && ["exists", "collision"]
                .into_iter()
                .any(|reason| diagnostic.contains(reason)),
        "the error must identify the occupied frame:\n{}",
        output_text(result)
    );
}

#[test]
fn overwrite_numbered_sequence_replaces_only_rendered_frame_leaves() {
    let (temp, input_pattern, output_pattern) = shared_sequence_collision_fixture();
    let shared = output_pattern.parent().unwrap();
    let out_of_range = shared.join("frame-099.png");
    image::save_buffer(
        &out_of_range,
        &[33, 40, 92, 177],
        1,
        1,
        image::ColorType::Rgba8,
    )
    .unwrap();
    let out_of_range_bytes = fs::read(&out_of_range).unwrap();
    #[cfg(unix)]
    let out_of_range_link = {
        let path = shared.join("frame-100.png");
        std::os::unix::fs::symlink(&out_of_range, &path).unwrap();
        path
    };

    let result = run_mforge(&[
        "--overwrite",
        "-i",
        &format!("base={}", input_pattern.display()),
        "-r",
        "4/1",
        "-vf",
        "exposure=stops=1",
        "-o",
        output_pattern.to_str().unwrap(),
    ]);
    if skip_if_gpu_unavailable(&result, "Explicit numbered sequence overwrite") {
        return;
    }
    assert!(result.status.success(), "{}", output_text(&result));

    for ordinal in 1..=4 {
        let input = image::open(input_pattern.with_file_name(format!("source-{ordinal:03}.png")))
            .unwrap()
            .into_rgba8();
        let output = image::open(shared.join(format!("frame-{ordinal:03}.png")))
            .unwrap()
            .into_rgba8();
        assert_eq!(output.dimensions(), (17, 13));
        for (index, (actual, source)) in output.pixels().zip(input.pixels()).enumerate() {
            assert_eq!(
                actual.0,
                [
                    source[0].saturating_mul(2),
                    source[1].saturating_mul(2),
                    source[2].saturating_mul(2),
                    source[3],
                ],
                "frame {ordinal}, pixel {index} must match one-stop exposure"
            );
        }
    }
    assert_eq!(fs::read(&out_of_range).unwrap(), out_of_range_bytes);
    #[cfg(unix)]
    assert_eq!(fs::read_link(&out_of_range_link).unwrap(), out_of_range);
    assert_eq!(
        fs::read(shared.join("keep.txt")).unwrap(),
        b"unrelated shared file"
    );
    assert_eq!(
        fs::read_dir(shared).unwrap().count(),
        6 + usize::from(cfg!(unix))
    );
    assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 2);
}

#[cfg(unix)]
#[test]
fn overwrite_numbered_sequence_refuses_an_aliased_input_frame() {
    use std::os::unix::fs::MetadataExt;

    let (temp, input_pattern, output_pattern) = shared_sequence_collision_fixture();
    let source = input_pattern.with_file_name("source-002.png");
    let destination = output_pattern.with_file_name("frame-002.png");
    fs::remove_file(&destination).unwrap();
    fs::hard_link(&source, &destination).unwrap();
    let bytes = fs::read(&source).unwrap();
    let original = fs::metadata(&source).unwrap();

    let result = Command::new(env!("CARGO_BIN_EXE_mforge"))
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .args([
            "--overwrite",
            "-i",
            &format!("base={}", input_pattern.display()),
            "-r",
            "4/1",
            "-vf",
            "exposure=stops=1",
            "-o",
        ])
        .arg(&output_pattern)
        .output()
        .expect("run numbered input alias preflight");

    assert!(!result.status.success());
    for path in [&source, &destination] {
        assert_eq!(fs::read(path).unwrap(), bytes);
        let actual = fs::metadata(path).unwrap();
        assert_eq!(
            (actual.dev(), actual.ino()),
            (original.dev(), original.ino())
        );
    }
    let shared = output_pattern.parent().unwrap();
    assert!(!shared.join("frame-001.png").exists());
    assert_eq!(
        fs::read(shared.join("keep.txt")).unwrap(),
        b"unrelated shared file"
    );
    assert_eq!(fs::read_dir(shared).unwrap().count(), 2);
    assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 2);
    let diagnostic = output_text(&result);
    assert!(
        diagnostic.contains("alias")
            && ["source-002.png", "frame-002.png"]
                .into_iter()
                .any(|name| diagnostic.contains(name)),
        "numbered input alias must be identified before GPU setup:\n{diagnostic}"
    );
}

#[test]
fn legacy_overwrite_sequence_preserves_unrendered_tail_and_matches_ordinary_run() {
    let (temp, input_pattern, occupied_pattern) = shared_sequence_collision_fixture();
    let shared = occupied_pattern.parent().unwrap();
    let tail = shared.join("frame-099.png");
    let tail_bytes = b"pre-existing out-of-range frame bytes";
    fs::write(&tail, tail_bytes).unwrap();
    let ordinary_dir = temp.path().join("ordinary");
    fs::create_dir(&ordinary_dir).unwrap();
    let ordinary_pattern = ordinary_dir.join("frame-%03d.png");
    let cache = input_pattern.with_file_name("source-cache");
    let sources = (1..=4)
        .map(|ordinal| {
            image::open(input_pattern.with_file_name(format!("source-{ordinal:03}.png")))
                .unwrap()
                .into_rgba8()
        })
        .collect::<Vec<_>>();
    let mut arguments = vec![
        "sequence",
        input_pattern.to_str().unwrap(),
        "4/1",
        "1",
        cache.to_str().unwrap(),
        "-o",
        ordinary_pattern.to_str().unwrap(),
    ];

    let ordinary = run_mforge(&arguments);
    assert!(ordinary.status.success(), "{}", output_text(&ordinary));
    assert!(cache.with_extension("mfindex").is_file());
    fs::remove_file(input_pattern.with_file_name("source-004.png")).unwrap();
    fs::write(shared.join("frame-004.png"), b"occupied cached frame").unwrap();
    *arguments.last_mut().unwrap() = occupied_pattern.to_str().unwrap();
    arguments.push("--overwrite");
    let result = run_mforge(&arguments);
    assert!(result.status.success(), "{}", output_text(&result));

    for ordinal in 1..=4 {
        let name = format!("frame-{ordinal:03}.png");
        let replacement = image::open(shared.join(&name)).unwrap().into_rgba8();
        let ordinary = image::open(ordinary_dir.join(name)).unwrap().into_rgba8();
        assert_eq!(replacement, ordinary, "legacy replacement frame {ordinal}");
        assert_eq!(
            replacement,
            sources[ordinal - 1],
            "legacy passthrough frame {ordinal}"
        );
    }
    assert_eq!(fs::read(&tail).unwrap(), tail_bytes);
    assert_eq!(
        fs::read(shared.join("keep.txt")).unwrap(),
        b"unrelated shared file"
    );
    assert_eq!(fs::read_dir(shared).unwrap().count(), 6);
    assert_eq!(fs::read_dir(&ordinary_dir).unwrap().count(), 4);
    assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 3);
}

#[test]
fn legacy_overwrite_video_replaces_a_silent_cfr_output_with_ordinary_run_parity() {
    let temp = TestDirectory::new();
    let frames = temp.path().join("captures");
    fs::create_dir(&frames).unwrap();
    let pattern = frames.join("source-%03d.png");
    create_odd_sized_input_sequence(&pattern);
    let source = temp.path().join("source.mkv");
    encode_rgba_video(&pattern, &source, 4, None);
    let occupied = temp.path().join("occupied.mkv");
    let previous = b"previous video bytes";
    fs::write(&occupied, previous).unwrap();
    let ordinary = temp.path().join("ordinary.mkv");
    let cache = frames.join("video-cache");

    let result = run_mforge(&[
        "video",
        source.to_str().unwrap(),
        cache.to_str().unwrap(),
        "-o",
        occupied.to_str().unwrap(),
        "--overwrite",
    ]);
    assert!(result.status.success(), "{}", output_text(&result));
    let control = run_mforge(&[
        "video",
        source.to_str().unwrap(),
        cache.to_str().unwrap(),
        "-o",
        ordinary.to_str().unwrap(),
    ]);
    assert!(control.status.success(), "{}", output_text(&control));
    assert_ne!(fs::read(&occupied).unwrap(), previous);

    let decode = |path: &Path| {
        FrameSequence::open_with_format(Input::video(path), PixelFormat::Rgba8, None).unwrap()
    };
    let mut replacement = decode(&occupied);
    let mut ordinary = decode(&ordinary);
    let rate = FrameRate::new(4, 1).unwrap();
    assert_eq!(replacement.frame_rate(), Some(rate));
    assert_eq!(ordinary.frame_rate(), Some(rate));
    for index in 0..4_u64 {
        let actual = replacement
            .next_envelope()
            .unwrap()
            .expect("replacement video frame");
        let expected = ordinary
            .next_envelope()
            .unwrap()
            .expect("ordinary video frame");
        assert_eq!(actual.index, index);
        assert_eq!(expected.index, index);
        assert_eq!(actual.pts_seconds, index as f64 / 4.0);
        assert_eq!(actual.pts_seconds, expected.pts_seconds);
        let actual = actual.packed().unwrap();
        let expected = expected.packed().unwrap();
        assert_eq!((actual.width, actual.height), (17, 13));
        assert_eq!(actual.pixels, expected.pixels, "legacy video frame {index}");
    }
    assert!(replacement.next_envelope().unwrap().is_none());
    assert!(ordinary.next_envelope().unwrap().is_none());
    assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 4);
}

#[test]
fn legacy_sequence_blur_still_writes_ordered_reference_matching_frames() {
    let temp = TestDirectory::new();
    let input_pattern = temp.path().join("legacy-source-%03d.png");
    let output_pattern = temp.path().join("legacy-output-%03d.png");
    let cache_stem = temp.path().join("legacy-cache");
    create_odd_sized_input_sequence(&input_pattern);
    let input_pattern_arg = input_pattern.to_string_lossy().into_owned();
    let output_pattern_arg = output_pattern.to_string_lossy().into_owned();
    let cache_stem_arg = cache_stem.to_string_lossy().into_owned();

    let output = run_mforge(&[
        "sequence",
        &input_pattern_arg,
        "4/1",
        "1",
        &cache_stem_arg,
        "--output",
        &output_pattern_arg,
        "--blur",
        "3,1.2",
    ]);
    if skip_if_gpu_unavailable(&output, "legacy sequence blur") {
        return;
    }
    let text = output_text(&output);
    assert!(
        output.status.success(),
        "legacy sequence blur invocation failed:\n{text}"
    );
    assert!(
        text.contains("streaming into cache"),
        "a fresh cache stem should follow the existing decode/cache path:\n{text}"
    );

    let blur = GaussianBlur::new(3, 1.2).unwrap();
    let mut inputs = sequence(&input_pattern);
    let mut outputs = sequence(&output_pattern);
    let interpreted_rate = FrameRate::new(4, 1).unwrap();
    assert_eq!(inputs.frame_rate(), Some(interpreted_rate));
    assert_eq!(outputs.frame_rate(), Some(interpreted_rate));
    let mut frame_index = 0_u64;
    loop {
        let input = inputs.next_envelope().expect("input frame should decode");
        let processed = outputs.next_envelope().expect("output frame should decode");
        let (input, processed) = match (input, processed) {
            (Some(input), Some(processed)) => (input, processed),
            (None, None) => break,
            _ => panic!(
                "legacy sequence output count must match source order at frame {frame_index}"
            ),
        };
        assert_eq!(input.index, frame_index, "legacy source frame ordering");
        assert_eq!(processed.index, frame_index, "legacy output frame ordering");
        let expected_timestamp = frame_index as f64 / 4.0;
        assert!(
            (input.pts_seconds - expected_timestamp).abs() < 1.0e-9,
            "legacy source timestamp should follow 4 fps at frame {frame_index}: {}",
            input.pts_seconds
        );
        assert!(
            (processed.pts_seconds - expected_timestamp).abs() < 1.0e-9,
            "legacy output timestamp should follow 4 fps at frame {frame_index}: {}",
            processed.pts_seconds
        );
        let source = input.packed().unwrap();
        let actual = processed.packed().unwrap();
        assert_eq!((actual.width, actual.height), (17, 13));
        let expected = blur_rgba8(&source.pixels, source.width, source.height, blur)
            .expect("CPU blur reference should accept the decoded source");
        assert_matches_blur_oracle(&expected, &actual.pixels, frame_index);
        frame_index += 1;
    }
    assert_eq!(frame_index, 4, "legacy command should emit all four frames");
    assert!(
        output_pattern
            .with_file_name("legacy-output-001.png")
            .is_file()
    );
    assert!(
        output_pattern
            .with_file_name("legacy-output-004.png")
            .is_file()
    );
}

#[test]
fn executes_sobel_filtergraph_on_numbered_png_sequence_and_writes_ordered_pixels() {
    let temp = TestDirectory::new();
    let input_pattern = temp.path().join("source-%03d.png");
    let output_pattern = temp.path().join("sobel-%03d.png");
    create_odd_sized_input_sequence(&input_pattern);
    let input_pattern_arg = input_pattern.to_string_lossy().into_owned();
    let output_pattern_arg = output_pattern.to_string_lossy().into_owned();

    let output = run_mforge(&[
        "-i",
        &format!("base={input_pattern_arg}"),
        "--fps",
        "4/1",
        "-vf",
        "sobel",
        "-map",
        "[out]",
        "-o",
        &output_pattern_arg,
    ]);
    if skip_if_gpu_unavailable(&output, "Sobel filtergraph PNG sequence") {
        return;
    }
    let text = output_text(&output);
    assert!(
        output.status.success(),
        "Sobel filtergraph invocation failed:\n{text}"
    );

    let mut inputs = sequence(&input_pattern);
    let mut outputs = sequence(&output_pattern);
    let interpreted_rate = FrameRate::new(4, 1).unwrap();
    assert_eq!(inputs.frame_rate(), Some(interpreted_rate));
    assert_eq!(outputs.frame_rate(), Some(interpreted_rate));
    let mut frame_index = 0_u64;
    loop {
        let input = inputs.next_envelope().expect("input frame should decode");
        let processed = outputs.next_envelope().expect("output frame should decode");
        let (input, processed) = match (input, processed) {
            (Some(input), Some(processed)) => (input, processed),
            (None, None) => break,
            _ => panic!(
                "CLI output sequence length must match source order and count at frame {frame_index}"
            ),
        };
        assert_eq!(input.index, frame_index, "source frame ordering");
        assert_eq!(processed.index, frame_index, "output frame ordering");
        let expected_timestamp = frame_index as f64 / 4.0;
        assert!(
            (input.pts_seconds - expected_timestamp).abs() < 1.0e-9,
            "source frame {frame_index} timestamp should follow the declared 4 fps input rate: {}",
            input.pts_seconds
        );
        assert!(
            (processed.pts_seconds - expected_timestamp).abs() < 1.0e-9,
            "output frame {frame_index} timestamp should follow the declared 4 fps input rate: {}",
            processed.pts_seconds
        );
        let source = input.packed().unwrap();
        let actual = processed.packed().unwrap();
        assert_eq!(
            (actual.width, actual.height),
            (17, 13),
            "Sobel frame {frame_index} must retain the source extent"
        );
        let expected = sobel_rgba8(&source.pixels, source.width, source.height)
            .expect("CPU Sobel reference should accept the decoded source");
        let (maximum_error, bad_pixels) =
            assert_matches_sobel_oracle(&expected, &actual.pixels, frame_index);
        eprintln!(
            "Sobel CLI CPU oracle: frame {frame_index}, max byte error {maximum_error}, bad pixels {bad_pixels}/221"
        );
        frame_index += 1;
    }
    assert_eq!(frame_index, 4, "the source fixture has four frames");
    assert!(
        output_pattern.with_file_name("sobel-001.png").is_file(),
        "CLI must create the first numbered Sobel PNG artifact"
    );
    assert!(
        output_pattern.with_file_name("sobel-004.png").is_file(),
        "CLI must create the final numbered Sobel PNG artifact"
    );
}

#[test]
fn executes_exposure_then_sobel_on_odd_sized_sequence_against_cpu_oracle() {
    let temp = TestDirectory::new();
    let input_pattern = temp.path().join("source-%03d.png");
    let output_pattern = temp.path().join("exposure-sobel-%03d.png");
    create_odd_sized_input_sequence(&input_pattern);
    let input_pattern_arg = input_pattern.to_string_lossy().into_owned();
    let output_pattern_arg = output_pattern.to_string_lossy().into_owned();

    let output = run_mforge(&[
        "-i",
        &format!("base={input_pattern_arg}"),
        "--fps",
        "4/1",
        "-filter-complex",
        "[base]exposure=stops=0.75[exposed];[exposed]sobel[edges]",
        "-map",
        "[edges]",
        "-o",
        &output_pattern_arg,
    ]);
    if skip_if_gpu_unavailable(&output, "Exposure→Sobel filtergraph PNG sequence") {
        return;
    }
    let text = output_text(&output);
    assert!(
        output.status.success(),
        "Exposure→Sobel filtergraph invocation failed:\n{text}"
    );

    let exposure = Exposure::new(0.75).expect("fixture Exposure stops should be valid");
    let mut inputs = sequence(&input_pattern);
    let mut outputs = sequence(&output_pattern);
    let interpreted_rate = FrameRate::new(4, 1).unwrap();
    assert_eq!(inputs.frame_rate(), Some(interpreted_rate));
    assert_eq!(outputs.frame_rate(), Some(interpreted_rate));

    let mut frame_index = 0_u64;
    loop {
        let input = inputs.next_envelope().expect("input frame should decode");
        let processed = outputs.next_envelope().expect("output frame should decode");
        let (input, processed) = match (input, processed) {
            (Some(input), Some(processed)) => (input, processed),
            (None, None) => break,
            _ => panic!(
                "Exposure→Sobel output count/order differs from source at frame {frame_index}"
            ),
        };
        assert_eq!(input.index, frame_index, "source frame ordering");
        assert_eq!(processed.index, frame_index, "output frame ordering");
        let expected_timestamp = frame_index as f64 / 4.0;
        assert!(
            (input.pts_seconds - expected_timestamp).abs() < 1.0e-9,
            "source frame {frame_index} timestamp should follow 4 fps: {}",
            input.pts_seconds
        );
        assert!(
            (processed.pts_seconds - expected_timestamp).abs() < 1.0e-9,
            "output frame {frame_index} timestamp should follow 4 fps: {}",
            processed.pts_seconds
        );

        let source = input.packed().expect("source should be packed RGBA8");
        let actual = processed.packed().expect("result should be packed RGBA8");
        assert_eq!(
            (actual.width, actual.height),
            (17, 13),
            "Exposure→Sobel frame {frame_index} must retain source dimensions"
        );

        let exposed = exposure_rgba8(&source.pixels, source.width, source.height, exposure)
            .expect("CPU Exposure reference should accept the deterministic fixture");
        let expected = sobel_rgba8(&exposed, source.width, source.height)
            .expect("CPU Sobel reference should accept CPU Exposure output");
        let (maximum_error, bad_pixels) =
            assert_matches_sobel_oracle(&expected, &actual.pixels, frame_index);
        let (expected_pixels, expected_tail) = expected.as_chunks::<4>();
        let (actual_pixels, actual_tail) = actual.pixels.as_chunks::<4>();
        assert!(expected_tail.is_empty() && actual_tail.is_empty());
        for (pixel_index, (expected_pixel, actual_pixel)) in
            expected_pixels.iter().zip(actual_pixels).enumerate()
        {
            assert_eq!(
                actual_pixel[3], expected_pixel[3],
                "frame {frame_index}, pixel {pixel_index}: alpha must remain exact"
            );
        }
        eprintln!(
            "Exposure→Sobel CPU oracle: frame {frame_index}, max byte error {maximum_error}, bad pixels {bad_pixels}/221"
        );
        frame_index += 1;
    }
    assert_eq!(frame_index, 4, "fixture has exactly four ordered frames");
    assert!(
        output_pattern
            .with_file_name("exposure-sobel-001.png")
            .is_file(),
        "CLI must publish the first numbered output artifact"
    );
    assert!(
        output_pattern
            .with_file_name("exposure-sobel-004.png")
            .is_file(),
        "CLI must publish the final numbered output artifact"
    );
}

#[test]
fn executes_shuffle_filtergraph_for_synchronized_numbered_sequences() {
    let temp = TestDirectory::new();
    let primary_pattern = temp.path().join("primary-%03d.png");
    let secondary_pattern = temp.path().join("secondary-%03d.png");
    create_odd_sized_input_sequence(&primary_pattern);
    create_constant_input_sequence(&secondary_pattern, [19, 37, 83, 211], 4);
    let output_pattern = temp.path().join("shuffled-%03d.png");
    let primary = primary_pattern.to_string_lossy().into_owned();
    let secondary = secondary_pattern.to_string_lossy().into_owned();
    let output_path = output_pattern.to_string_lossy().into_owned();
    let graph = "[primary][secondary]shuffle=red=secondary.blue:green=primary.green:blue=secondary.red:alpha=primary.alpha[out]";

    let output = run_mforge(&[
        "-i",
        &format!("primary={primary}"),
        "-i",
        &format!("secondary={secondary}"),
        "-filter-complex",
        graph,
        "-map",
        "[out]",
        "-o",
        &output_path,
    ]);
    if skip_if_gpu_unavailable(&output, "Shuffle filtergraph PNG sequences") {
        return;
    }
    let text = output_text(&output);
    assert!(
        output.status.success(),
        "Shuffle invocation failed:\n{text}"
    );

    let mut primary_frames = sequence(&primary_pattern);
    let mut secondary_frames = sequence(&secondary_pattern);
    let mut output_frames = sequence(&output_pattern);
    for index in 0..4_u64 {
        let primary = primary_frames
            .next_envelope()
            .unwrap()
            .expect("primary frame should exist");
        let secondary = secondary_frames
            .next_envelope()
            .unwrap()
            .expect("secondary frame should exist");
        let actual = output_frames
            .next_envelope()
            .unwrap()
            .expect("output frame should exist");
        assert_eq!(primary.index, secondary.index, "aligned input index");
        assert_eq!(
            primary.pts_seconds, secondary.pts_seconds,
            "aligned input timestamp"
        );
        let primary = primary.packed().unwrap();
        let secondary = secondary.packed().unwrap();
        let actual = actual.packed().unwrap();
        let (primary_pixels, _) = primary.pixels.as_chunks::<4>();
        let (secondary_pixels, _) = secondary.pixels.as_chunks::<4>();
        let (actual_pixels, _) = actual.pixels.as_chunks::<4>();
        for (pixel, ((base, overlay), result)) in primary_pixels
            .iter()
            .zip(secondary_pixels)
            .zip(actual_pixels)
            .enumerate()
        {
            assert_eq!(
                result[0], overlay[2],
                "frame {index}, pixel {pixel}: secondary blue routes to red"
            );
            assert_eq!(
                result[1].abs_diff(base[1]),
                0,
                "frame {index}, pixel {pixel}: primary green is preserved"
            );
            assert_eq!(
                result[2], overlay[0],
                "frame {index}, pixel {pixel}: secondary red routes to blue"
            );
            assert_eq!(
                result[3], base[3],
                "frame {index}, pixel {pixel}: primary alpha is preserved"
            );
        }
    }
    assert!(output_pattern.with_file_name("shuffled-001.png").is_file());
    assert!(output_pattern.with_file_name("shuffled-004.png").is_file());
}

#[test]
fn executes_blend_with_alpha_matte_and_composes_with_sobel() {
    let temp = TestDirectory::new();
    let base_pattern = temp.path().join("base-%03d.png");
    let foreground_pattern = temp.path().join("foreground-%03d.png");
    let matte_pattern = temp.path().join("matte-%03d.png");
    let output_pattern = temp.path().join("blend-%03d.png");
    let no_matte_pattern = temp.path().join("blend-no-matte-%03d.png");
    let base_frames = write_rgba_sequences(&base_pattern, 2, |x, y, frame| {
        [
            (x * 9 + y * 3 + frame * 17) as u8,
            (y * 13 + x * 5) as u8,
            37,
            255,
        ]
    });
    let foreground_frames = write_rgba_sequences(&foreground_pattern, 2, |x, y, frame| {
        [210, (x * 7 + y * 11) as u8, (x * 3 + frame * 29) as u8, 220]
    });
    let matte_frames = write_rgba_sequences(&matte_pattern, 2, |x, y, frame| {
        let alpha = [0, 128, 255][(x + y + frame) as usize % 3];
        [255, 0, 255, alpha]
    });
    let base = base_pattern.to_string_lossy().into_owned();
    let foreground = foreground_pattern.to_string_lossy().into_owned();
    let matte = matte_pattern.to_string_lossy().into_owned();
    let output = output_pattern.to_string_lossy().into_owned();
    let graph =
        "[base][foreground][matte]blend=mode=screen:opacity=0.8[composite];[composite]sobel[out]";
    let result = run_mforge(&[
        "-i",
        &format!("base={base}"),
        "-i",
        &format!("foreground={foreground}"),
        "-i",
        &format!("matte={matte}"),
        "-filter-complex",
        graph,
        "-map",
        "[out]",
        "-o",
        &output,
    ]);
    if skip_if_gpu_unavailable(&result, "Blend with matte filtergraph sequences") {
        return;
    }
    let text = output_text(&result);
    assert!(
        result.status.success(),
        "Blend CLI invocation failed:\n{text}"
    );

    let no_matte = no_matte_pattern.to_string_lossy().into_owned();
    let no_matte_result = run_mforge(&[
        "-i",
        &format!("base={base}"),
        "-i",
        &format!("foreground={foreground}"),
        "-filter-complex",
        "[base][foreground]blend=mode=normal:opacity=1[out]",
        "-map",
        "[out]",
        "-o",
        &no_matte,
    ]);
    assert!(
        no_matte_result.status.success(),
        "two-layer Blend CLI invocation failed:\n{}",
        output_text(&no_matte_result)
    );
    let mut no_matte_frames = sequence(&no_matte_pattern);
    let normal = Blend::new(BlendMode::Normal, 1.0).unwrap();
    let mut no_matte_max_error = 0_u8;
    for index in 0..2 {
        let envelope = no_matte_frames.next_envelope().unwrap().unwrap();
        let frame = envelope.packed().unwrap();
        let expected = blend_rgba8(
            &base_frames[index],
            &foreground_frames[index],
            17,
            13,
            normal,
        )
        .unwrap();
        for (byte_index, (expected, actual)) in expected.iter().zip(&frame.pixels).enumerate() {
            no_matte_max_error = no_matte_max_error.max(expected.abs_diff(*actual));
            assert!(
                expected.abs_diff(*actual) <= 3,
                "no-matte frame {index}, byte {byte_index}: expected {expected}, got {actual}"
            );
        }
    }
    assert!(no_matte_frames.next_envelope().unwrap().is_none());

    let mut rendered = sequence(&output_pattern);
    let config = Blend::new(BlendMode::Screen, 0.8).unwrap();
    let mut composed_max_error = 0_u8;
    for index in 0..2_usize {
        let actual = rendered
            .next_envelope()
            .unwrap()
            .expect("output frame should exist");
        assert_eq!(actual.index, index as u64);
        assert_eq!(actual.pts_seconds, index as f64 / 4.0);
        let actual = actual.packed().unwrap();
        let mut masked_foreground = foreground_frames[index].clone();
        let (foreground_pixels, foreground_tail) = masked_foreground.as_chunks_mut::<4>();
        let (matte_pixels, matte_tail) = matte_frames[index].as_chunks::<4>();
        assert!(foreground_tail.is_empty() && matte_tail.is_empty());
        for (pixel, matte) in foreground_pixels.iter_mut().zip(matte_pixels) {
            pixel[3] = ((u16::from(pixel[3]) * u16::from(matte[3]) + 127) / 255) as u8;
        }
        let blended = blend_rgba8(&base_frames[index], &masked_foreground, 17, 13, config).unwrap();
        let expected = sobel_rgba8(&blended, 17, 13).unwrap();
        assert_eq!(actual.pixels.len(), expected.len());
        for (byte_index, (expected, actual)) in expected.iter().zip(&actual.pixels).enumerate() {
            composed_max_error = composed_max_error.max(expected.abs_diff(*actual));
            assert!(
                expected.abs_diff(*actual) <= 3,
                "frame {index}, byte {byte_index}: expected {expected}, got {actual}, exceeds blend GPU oracle tolerance"
            );
        }
    }
    assert!(
        rendered.next_envelope().unwrap().is_none(),
        "output must contain exactly two frames"
    );
    eprintln!(
        "CLI Blend required-Metal observed max byte error: Normal {no_matte_max_error}, masked Screen→Sobel {composed_max_error}; workload 17x13, two frames"
    );
}

#[test]
fn broadcasts_still_image_across_primary_sequence() {
    let temp = TestDirectory::new();
    let base_pattern = temp.path().join("base-%03d.png");
    let still_path = temp.path().join("overlay.png");
    let output_pattern = temp.path().join("still-blend-%03d.png");
    let base_frames = write_rgba_sequences(&base_pattern, 4, |x, y, frame| {
        [
            (x * 9 + y * 3 + frame * 31) as u8,
            (y * 13 + x * 5 + frame * 17) as u8,
            (37 + frame * 43) as u8,
            255,
        ]
    });
    let still_pixels = (0..13_u32)
        .flat_map(|y| {
            (0..17_u32).flat_map(move |x| {
                [
                    (210 + x * 2) as u8,
                    (35 + y * 7) as u8,
                    (x * 5 + y * 3) as u8,
                    [64, 128, 192, 255][((x + 2 * y) % 4) as usize],
                ]
            })
        })
        .collect::<Vec<_>>();
    image::save_buffer(&still_path, &still_pixels, 17, 13, image::ColorType::Rgba8)
        .expect("RGBA still fixture should save");

    let base = base_pattern.to_string_lossy().into_owned();
    let still = still_path.to_string_lossy().into_owned();
    let output = output_pattern.to_string_lossy().into_owned();
    let result = run_mforge(&[
        "-i",
        &format!("base={base}"),
        "-i",
        &format!("overlay=still:{still}"),
        "-filter-complex",
        "[base][overlay]blend=mode=normal:opacity=1[out]",
        "-map",
        "[out]",
        "-o",
        &output,
    ]);
    if skip_if_gpu_unavailable(&result, "Blend still-image broadcast") {
        return;
    }
    assert!(
        result.status.success(),
        "still-image broadcast invocation failed:\n{}",
        output_text(&result)
    );

    assert!(
        output_pattern
            .with_file_name("still-blend-001.png")
            .is_file()
    );
    assert!(
        output_pattern
            .with_file_name("still-blend-004.png")
            .is_file()
    );
    let mut rendered = sequence(&output_pattern);
    assert_eq!(
        rendered.frame_rate(),
        Some(FrameRate::new(4, 1).unwrap()),
        "the moving primary sequence must determine output rate"
    );
    let config = Blend::new(BlendMode::Normal, 1.0).unwrap();
    for (index, base_pixels) in base_frames.iter().enumerate() {
        let actual = rendered
            .next_envelope()
            .unwrap()
            .unwrap_or_else(|| panic!("broadcast output frame {index} should exist"));
        assert_eq!(actual.index, index as u64, "output frame index");
        assert_eq!(actual.pts_seconds, index as f64 / 4.0, "output frame PTS");
        let frame = actual.packed().unwrap();
        assert_eq!((frame.width, frame.height), (17, 13), "output extent");
        let expected = blend_rgba8(base_pixels, &still_pixels, 17, 13, config).unwrap();
        for (byte_index, (expected, actual)) in expected.iter().zip(&frame.pixels).enumerate() {
            assert!(
                expected.abs_diff(*actual) <= 3,
                "frame {index}, byte {byte_index}: expected {expected}, got {actual}"
            );
        }
    }
    assert!(
        rendered.next_envelope().unwrap().is_none(),
        "still input must not extend the primary's four-frame timeline"
    );
}

#[test]
fn broadcasts_still_image_over_video_primary_timeline() {
    let temp = TestDirectory::new();
    let source_pattern = temp.path().join("video-source-%03d.png");
    let video_path = temp.path().join("base.mkv");
    let still_path = temp.path().join("overlay.png");
    let output_pattern = temp.path().join("video-still-blend-%03d.png");
    write_rgba_sequences(&source_pattern, 3, |x, y, frame| {
        [
            (x * 9 + y * 3 + frame * 31) as u8,
            (y * 13 + x * 5 + frame * 17) as u8,
            (37 + frame * 43) as u8,
            255,
        ]
    });
    let encode = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            "4",
            "-start_number",
            "1",
            "-i",
        ])
        .arg(&source_pattern)
        .args(["-frames:v", "3", "-c:v", "png", "-pix_fmt", "rgba"])
        .arg(&video_path)
        .output()
        .expect("FFmpeg should encode a lossless PNG video fixture");
    assert!(
        encode.status.success(),
        "lossless video fixture encode failed:\n{}",
        String::from_utf8_lossy(&encode.stderr)
    );

    let still_pixels = (0..13_u32)
        .flat_map(|y| {
            (0..17_u32).flat_map(move |x| {
                [
                    (210 + x * 2) as u8,
                    (35 + y * 7) as u8,
                    (x * 5 + y * 3) as u8,
                    [64, 128, 192, 255][((x + 2 * y) % 4) as usize],
                ]
            })
        })
        .collect::<Vec<_>>();
    image::save_buffer(&still_path, &still_pixels, 17, 13, image::ColorType::Rgba8)
        .expect("RGBA still fixture should save");

    let video = video_path.to_string_lossy().into_owned();
    let still = still_path.to_string_lossy().into_owned();
    let output = output_pattern.to_string_lossy().into_owned();
    let result = run_mforge(&[
        "-i",
        &format!("base={video}"),
        "-i",
        &format!("overlay=still:{still}"),
        "-filter-complex",
        "[base][overlay]blend=mode=normal:opacity=1[out]",
        "-map",
        "[out]",
        "-o",
        &output,
    ]);
    if skip_if_gpu_unavailable(&result, "Blend still-image broadcast over video") {
        return;
    }
    assert!(
        result.status.success(),
        "video/still Blend invocation failed:\n{}",
        output_text(&result)
    );

    let mut source =
        FrameSequence::open_with_format(Input::video(&video_path), PixelFormat::Rgba8, None)
            .expect("lossless video source should decode");
    let mut rendered = sequence(&output_pattern);
    assert_eq!(
        source.frame_rate(),
        rendered.frame_rate(),
        "output rate should follow the video primary"
    );
    let config = Blend::new(BlendMode::Normal, 1.0).unwrap();
    for expected_index in 0..3_u64 {
        let input = source
            .next_envelope()
            .unwrap()
            .unwrap_or_else(|| panic!("video input frame {expected_index} should exist"));
        let output = rendered
            .next_envelope()
            .unwrap()
            .unwrap_or_else(|| panic!("video/still output frame {expected_index} should exist"));
        assert_eq!(output.index, input.index, "primary frame order");
        assert_eq!(output.pts_seconds, input.pts_seconds, "primary frame PTS");
        let input = input.packed().unwrap();
        let output_pixels = &output.packed().unwrap().pixels;
        let expected = blend_rgba8(&input.pixels, &still_pixels, 17, 13, config).unwrap();
        for (byte_index, (expected, actual)) in expected.iter().zip(output_pixels).enumerate() {
            assert!(
                expected.abs_diff(*actual) <= 3,
                "video frame {expected_index}, byte {byte_index}: expected {expected}, got {actual}"
            );
        }
    }
    assert!(source.next_envelope().unwrap().is_none());
    assert!(rendered.next_envelope().unwrap().is_none());
}

#[test]
fn synchronizes_vfr_video_secondary_on_primary_pts_and_clears_outside_duration() {
    let temp = TestDirectory::new();
    let primary_pattern = temp.path().join("pts-primary-%03d.png");
    let secondary_pattern = temp.path().join("pts-secondary-%03d.png");
    let primary_video = temp.path().join("primary.mkv");
    let secondary_video = temp.path().join("secondary-vfr.mkv");
    let output_pattern = temp.path().join("pts-output/frame-%03d.png");

    write_rgba_sequences(&primary_pattern, 7, |x, y, frame| {
        [
            (x * 7 + frame * 21) as u8,
            (y * 11 + frame * 17) as u8,
            (x * 3 + y * 5 + frame * 9) as u8,
            255,
        ]
    });
    write_rgba_sequences(&secondary_pattern, 3, |_, _, frame| {
        [[190, 13, 27, 64], [12, 201, 45, 128], [25, 39, 220, 255]][frame as usize]
    });
    encode_rgba_video(&primary_pattern, &primary_video, 7, None);
    // In the input's 1/4-second tick, these frame PTS values become .25, .5, and 1.0 seconds.
    encode_rgba_video(
        &secondary_pattern,
        &secondary_video,
        3,
        Some("setpts='if(eq(N,0),1,if(eq(N,1),2,4))'"),
    );

    let mut secondary =
        FrameSequence::open_with_format(Input::video(&secondary_video), PixelFormat::Rgba8, None)
            .expect("VFR secondary fixture should decode");
    let mut secondary_frames = Vec::new();
    while let Some(frame) = secondary
        .next_envelope()
        .expect("secondary PTS frame should decode")
    {
        secondary_frames.push(frame);
    }
    let secondary_pts = secondary_frames
        .iter()
        .map(|frame| frame.pts_seconds)
        .collect::<Vec<_>>();
    assert_eq!(
        secondary_pts,
        [0.25, 0.5, 1.0],
        "fixture must retain its irregular PTS"
    );
    assert_ne!(
        secondary_pts[1] - secondary_pts[0],
        secondary_pts[2] - secondary_pts[1],
        "fixture timestamps must be variable-rate"
    );
    let secondary_end = ffprobe_duration(&secondary_video);
    assert!(
        secondary_end > *secondary_pts.last().unwrap(),
        "container end PTS {secondary_end} must follow the last sample"
    );
    let mut primary =
        FrameSequence::open_with_format(Input::video(&primary_video), PixelFormat::Rgba8, None)
            .expect("primary fixture should decode");
    let mut primary_frames = Vec::new();
    while let Some(frame) = primary
        .next_envelope()
        .expect("primary PTS frame should decode")
    {
        primary_frames.push(frame);
    }
    assert_eq!(primary_frames.len(), 7, "primary fixture frame count");
    assert!(
        secondary_pts[0] > primary_frames[0].pts_seconds,
        "secondary fixture must begin after the primary timeline"
    );
    assert!(
        secondary_end < primary_frames.last().unwrap().pts_seconds,
        "secondary fixture must end before the primary timeline"
    );

    let primary = primary_video.to_string_lossy().into_owned();
    let overlay = secondary_video.to_string_lossy().into_owned();
    let output = output_pattern.to_string_lossy().into_owned();
    let rendered = run_mforge(&[
        "-i",
        &format!("base={primary}"),
        "-i",
        &format!("overlay={overlay}"),
        "-filter-complex",
        "[base][overlay]blend=mode=normal:opacity=1[out]",
        "-map",
        "[out]",
        "-o",
        &output,
    ]);
    if skip_if_gpu_unavailable(&rendered, "VFR video-secondary Blend") {
        return;
    }
    assert!(
        rendered.status.success(),
        "VFR video secondary should synchronize against primary PTS:\n{}",
        output_text(&rendered)
    );

    let mut actual_frames = sequence(&output_pattern);
    let config = Blend::new(BlendMode::Normal, 1.0).unwrap();
    for (index, primary_frame) in primary_frames.iter().enumerate() {
        let actual = actual_frames
            .next_envelope()
            .unwrap()
            .unwrap_or_else(|| panic!("primary output frame {index} should exist"));
        let primary_pts = primary_frame.pts_seconds;
        assert_eq!(actual.index, primary_frame.index, "primary output ordering");
        assert_eq!(
            actual.pts_seconds, primary_pts,
            "output follows primary PTS"
        );

        let selected = if primary_pts < secondary_pts[0] || primary_pts >= secondary_end {
            None
        } else {
            secondary_frames
                .iter()
                .take_while(|frame| frame.pts_seconds <= primary_pts)
                .last()
                .map(|frame| &frame.packed().unwrap().pixels)
        };
        let transparent = vec![0; 17 * 13 * 4];
        let foreground = selected.map_or(transparent.as_slice(), Vec::as_slice);
        let base = &primary_frame.packed().unwrap().pixels;
        let expected = blend_rgba8(base, foreground, 17, 13, config).unwrap();
        let actual_pixels = &actual.packed().unwrap().pixels;
        for (byte_index, (expected, actual)) in expected.iter().zip(actual_pixels).enumerate() {
            assert!(
                expected.abs_diff(*actual) <= 3,
                "frame {index}, byte {byte_index}: primary PTS {primary_pts}, selected secondary PTS {:?}, expected {expected}, got {actual}",
                selected.map(|_| secondary_frames
                    .iter()
                    .take_while(|frame| frame.pts_seconds <= primary_pts)
                    .last()
                    .map(|frame| frame.pts_seconds))
            );
        }
    }
    assert!(
        actual_frames.next_envelope().unwrap().is_none(),
        "secondary duration must not extend primary output"
    );

    let foreground_path = temp.path().join("constant-foreground.png");
    let matte_output_pattern = temp.path().join("pts-matte-output/frame-%03d.png");
    let foreground_pixels = [180_u8, 80, 35, 255].repeat(17 * 13);
    image::save_buffer(
        &foreground_path,
        &foreground_pixels,
        17,
        13,
        image::ColorType::Rgba8,
    )
    .expect("foreground still fixture should save");
    let foreground = foreground_path.to_string_lossy().into_owned();
    let matte_output = matte_output_pattern.to_string_lossy().into_owned();
    let matte_rendered = run_mforge(&[
        "-i",
        &format!("base={primary}"),
        "-i",
        &format!("foreground=still:{foreground}"),
        "-i",
        &format!("matte={overlay}"),
        "-filter-complex",
        "[base][foreground][matte]blend=mode=normal:opacity=1[out]",
        "-map",
        "[out]",
        "-o",
        &matte_output,
    ]);
    if skip_if_gpu_unavailable(&matte_rendered, "VFR video-secondary Blend matte") {
        return;
    }
    assert!(
        matte_rendered.status.success(),
        "VFR video matte should synchronize against primary PTS:\n{}",
        output_text(&matte_rendered)
    );
    let mut matte_frames = sequence(&matte_output_pattern);
    for (index, primary_frame) in primary_frames.iter().enumerate() {
        let actual = matte_frames
            .next_envelope()
            .unwrap()
            .unwrap_or_else(|| panic!("primary matte output frame {index} should exist"));
        let primary_pts = primary_frame.pts_seconds;
        assert_eq!(
            actual.pts_seconds, primary_pts,
            "matte output follows primary PTS"
        );
        let selected = if primary_pts < secondary_pts[0] || primary_pts >= secondary_end {
            None
        } else {
            secondary_frames
                .iter()
                .take_while(|frame| frame.pts_seconds <= primary_pts)
                .last()
        };
        let mut masked_foreground = foreground_pixels.clone();
        if let Some(matte) = selected {
            let (foreground_pixels, foreground_tail) = masked_foreground.as_chunks_mut::<4>();
            let matte_pixels = &matte.packed().unwrap().pixels;
            let (matte_pixels, matte_tail) = matte_pixels.as_chunks::<4>();
            assert!(foreground_tail.is_empty() && matte_tail.is_empty());
            for (pixel, matte_pixel) in foreground_pixels.iter_mut().zip(matte_pixels) {
                pixel[3] = ((u16::from(pixel[3]) * u16::from(matte_pixel[3]) + 127) / 255) as u8;
            }
        } else {
            for pixel in masked_foreground.as_chunks_mut::<4>().0 {
                pixel[3] = 0;
            }
        }
        let expected = blend_rgba8(
            &primary_frame.packed().unwrap().pixels,
            &masked_foreground,
            17,
            13,
            config,
        )
        .unwrap();
        let actual_pixels = &actual.packed().unwrap().pixels;
        for (byte_index, (expected, actual)) in expected.iter().zip(actual_pixels).enumerate() {
            assert!(
                expected.abs_diff(*actual) <= 3,
                "matte frame {index}, byte {byte_index}, primary PTS {primary_pts}: expected {expected}, got {actual}"
            );
        }
    }
    assert!(matte_frames.next_envelope().unwrap().is_none());

    for (policy, expected_count) in [("hold", 7), ("loop", 7), ("trim", 5)] {
        let policy_pattern = temp
            .path()
            .join(format!("pts-{policy}-output/frame-%03d.png"));
        let policy_output = policy_pattern.to_string_lossy().into_owned();
        let policy_rendered = run_mforge(&[
            "-i",
            &format!("base={primary}"),
            "-i",
            &format!("overlay={overlay}"),
            "--input-policy",
            &format!("overlay={policy}"),
            "-filter-complex",
            "[base][overlay]blend=mode=normal:opacity=1[out]",
            "-map",
            "[out]",
            "-o",
            &policy_output,
        ]);
        assert!(
            policy_rendered.status.success(),
            "VFR policy {policy} should render:\n{}",
            output_text(&policy_rendered)
        );
        let mut actual = sequence(&policy_pattern);
        let mut policy_frame_count = 0;
        for (index, primary_frame) in primary_frames.iter().enumerate() {
            let primary_pts = primary_frame.pts_seconds;
            if policy == "trim" && primary_pts >= secondary_end {
                break;
            }
            let actual_frame = actual
                .next_envelope()
                .unwrap()
                .unwrap_or_else(|| panic!("policy {policy} output frame {index} should exist"));
            policy_frame_count += 1;
            assert_eq!(actual_frame.pts_seconds, primary_pts, "{policy} output PTS");
            let local_pts = match policy {
                "hold" => Some(primary_pts.clamp(secondary_pts[0], secondary_end)),
                "loop" if primary_pts < secondary_pts[0] => None,
                "loop" => Some(
                    secondary_pts[0]
                        + (primary_pts - secondary_pts[0])
                            .rem_euclid(secondary_end - secondary_pts[0]),
                ),
                "trim" if primary_pts < secondary_pts[0] => None,
                "trim" => Some(primary_pts),
                _ => unreachable!("policy table contains known values"),
            };
            let selected = local_pts.and_then(|local_pts| {
                secondary_frames
                    .iter()
                    .take_while(|frame| frame.pts_seconds <= local_pts)
                    .last()
            });
            let transparent = vec![0; 17 * 13 * 4];
            let foreground = selected
                .map(|frame| &frame.packed().unwrap().pixels)
                .unwrap_or(&transparent);
            let expected = blend_rgba8(
                &primary_frame.packed().unwrap().pixels,
                foreground,
                17,
                13,
                config,
            )
            .unwrap();
            let actual_pixels = &actual_frame.packed().unwrap().pixels;
            for (byte_index, (expected, actual)) in expected.iter().zip(actual_pixels).enumerate() {
                assert!(
                    expected.abs_diff(*actual) <= 3,
                    "policy {policy}, frame {index}, byte {byte_index}, PTS {primary_pts}: expected {expected}, got {actual}"
                );
            }
        }
        assert!(actual.next_envelope().unwrap().is_none());
        assert_eq!(
            policy_frame_count, expected_count,
            "policy {policy} frame count"
        );
    }

    let shuffle_pattern = temp.path().join("pts-shuffle-output/frame-%03d.png");
    let shuffle_output = shuffle_pattern.to_string_lossy().into_owned();
    let shuffled = run_mforge(&[
        "-i",
        &format!("base={primary}"),
        "-i",
        &format!("overlay={overlay}"),
        "-filter-complex",
        "[base][overlay]shuffle=red=secondary.red:green=primary.green:blue=secondary.blue:alpha=secondary.alpha[out]",
        "-map",
        "[out]",
        "-o",
        &shuffle_output,
    ]);
    assert!(
        shuffled.status.success(),
        "timestamp clear should feed transparent RGBA to Shuffle:\n{}",
        output_text(&shuffled)
    );
    let mut shuffled_frames = sequence(&shuffle_pattern);
    for (index, primary_frame) in primary_frames.iter().enumerate() {
        let actual = shuffled_frames
            .next_envelope()
            .unwrap()
            .unwrap_or_else(|| panic!("Shuffle output frame {index} should exist"));
        assert_eq!(actual.pts_seconds, primary_frame.pts_seconds, "Shuffle PTS");
        let selected = if primary_frame.pts_seconds < secondary_pts[0]
            || primary_frame.pts_seconds >= secondary_end
        {
            None
        } else {
            secondary_frames
                .iter()
                .take_while(|frame| frame.pts_seconds <= primary_frame.pts_seconds)
                .last()
        };
        let source = primary_frame.packed().unwrap().pixels.as_chunks::<4>().0;
        let secondary = selected.map(|frame| frame.packed().unwrap().pixels.as_chunks::<4>().0);
        let expected = source
            .iter()
            .enumerate()
            .flat_map(|(pixel_index, base)| {
                let overlay = secondary.map_or([0; 4], |pixels| pixels[pixel_index]);
                [overlay[0], base[1], overlay[2], overlay[3]]
            })
            .collect::<Vec<_>>();
        assert_eq!(
            actual.packed().unwrap().pixels,
            expected,
            "Shuffle frame {index}"
        );
    }
    assert!(shuffled_frames.next_envelope().unwrap().is_none());

    let unknown_end_video = temp.path().join("secondary-with-long-audio.mkv");
    let muxed = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(&secondary_video)
        .args([
            "-f",
            "lavfi",
            "-i",
            "anullsrc=channel_layout=mono:sample_rate=48000",
            "-t",
            "3",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "pcm_s16le",
        ])
        .arg(&unknown_end_video)
        .output()
        .expect("FFmpeg should mux a multi-stream end-metadata fixture");
    assert!(
        muxed.status.success(),
        "FFmpeg multi-stream fixture failed:\n{}",
        String::from_utf8_lossy(&muxed.stderr)
    );
    let mut unknown_end =
        FrameSequence::open_with_format(Input::video(&unknown_end_video), PixelFormat::Rgba8, None)
            .expect("multi-stream VFR fixture should decode");
    assert_eq!(
        unknown_end.source_end_pts_seconds(),
        None,
        "container duration must not be mistaken for video end when audio is longer"
    );
    let mut unknown_end_frames = Vec::new();
    while let Some(frame) = unknown_end.next_envelope().unwrap() {
        unknown_end_frames.push(frame);
    }

    let no_end_pattern = temp.path().join("no-end-clear/frame-%03d.png");
    let no_end_output = no_end_pattern.to_string_lossy().into_owned();
    let no_end_clear = run_mforge(&[
        "-i",
        &format!("base={primary}"),
        "-i",
        &format!("overlay={}", unknown_end_video.display()),
        "-filter-complex",
        "[base][overlay]blend=mode=normal:opacity=1[out]",
        "-map",
        "[out]",
        "-o",
        &no_end_output,
    ]);
    assert!(
        !no_end_clear.status.success(),
        "clear must reject a video source without an exact end boundary"
    );
    assert!(
        output_text(&no_end_clear).contains("requires end metadata"),
        "clear boundary diagnostic should be explicit: {}",
        output_text(&no_end_clear)
    );
    assert!(
        !no_end_pattern.with_file_name("frame-001.png").exists(),
        "metadata preflight failure must not create output artifacts"
    );

    let hold_pattern = temp.path().join("no-end-hold/frame-%03d.png");
    let hold_output = hold_pattern.to_string_lossy().into_owned();
    let hold_rendered = run_mforge(&[
        "-i",
        &format!("base={primary}"),
        "-i",
        &format!("overlay={}", unknown_end_video.display()),
        "--input-policy",
        "overlay=hold",
        "-filter-complex",
        "[base][overlay]blend=mode=normal:opacity=1[out]",
        "-map",
        "[out]",
        "-o",
        &hold_output,
    ]);
    assert!(
        hold_rendered.status.success(),
        "hold does not require a guessed source end:\n{}",
        output_text(&hold_rendered)
    );
    let mut held = sequence(&hold_pattern);
    for (index, primary_frame) in primary_frames.iter().enumerate() {
        let actual = held
            .next_envelope()
            .unwrap()
            .unwrap_or_else(|| panic!("hold output frame {index} should exist"));
        let primary_pts = primary_frame.pts_seconds;
        assert_eq!(actual.pts_seconds, primary_pts, "hold output PTS");
        let selected = if primary_pts < unknown_end_frames[0].pts_seconds {
            unknown_end_frames.first()
        } else {
            unknown_end_frames
                .iter()
                .take_while(|frame| frame.pts_seconds <= primary_pts)
                .last()
        }
        .expect("hold must select a source frame");
        let expected = blend_rgba8(
            &primary_frame.packed().unwrap().pixels,
            &selected.packed().unwrap().pixels,
            17,
            13,
            config,
        )
        .unwrap();
        assert_eq!(
            actual.packed().unwrap().pixels,
            expected,
            "hold frame {index}"
        );
    }
    assert!(held.next_envelope().unwrap().is_none());

    let vfr_primary_video = temp.path().join("primary-vfr.mkv");
    encode_rgba_video(
        &primary_pattern,
        &vfr_primary_video,
        7,
        Some("setpts='if(eq(N,0),0,if(eq(N,1),1,N+1))'"),
    );
    let vfr_primary_output_pattern = temp.path().join("vfr-primary-output/frame-%03d.png");
    let vfr_primary = run_mforge(&[
        "-i",
        &format!("base={}", vfr_primary_video.display()),
        "-i",
        &format!("overlay={}", secondary_video.display()),
        "-filter-complex",
        "[base][overlay]blend=mode=normal:opacity=1[out]",
        "-map",
        "[out]",
        "-o",
        &vfr_primary_output_pattern.to_string_lossy(),
    ]);
    assert!(
        !vfr_primary.status.success(),
        "VFR primary cannot be represented by this CLI's CFR output path"
    );
    assert!(
        output_text(&vfr_primary).contains("VFR primary output is not supported"),
        "VFR primary error should explain the output limitation: {}",
        output_text(&vfr_primary)
    );
    assert!(
        !vfr_primary_output_pattern.parent().unwrap().exists(),
        "VFR primary rejection must not publish a sequence output directory"
    );
}

#[test]
fn executes_blend_mask_fit_modes_with_different_matte_extents_on_gpu() {
    let temp = TestDirectory::new();
    let base_pattern = temp.path().join("fit-base-%03d.png");
    let foreground_pattern = temp.path().join("fit-foreground-%03d.png");
    let matte_pattern = temp.path().join("fit-matte-small-%03d.png");
    let large_matte_pattern = temp.path().join("fit-matte-large-%03d.png");
    let base_frames = write_rgba_sequences(&base_pattern, 2, |x, y, frame| {
        [x as u8 * 7, y as u8 * 11, (x + y + frame) as u8 * 5, 255]
    });
    let foreground_frames = write_rgba_sequences(&foreground_pattern, 2, |x, y, _frame| {
        [230_u8.saturating_sub(x as u8 * 3), y as u8 * 9, 90, 200]
    });
    let matte_frames = write_rgba_sequences_with_extent(&matte_pattern, 2, 7, 5, |x, y, frame| {
        [
            (x * 37 + frame * 13) as u8,
            (y * 43 + frame * 19) as u8,
            (x * 17 + y * 23) as u8,
            [0, 64, 128, 192, 255][(x + 2 * y + frame) as usize % 5],
        ]
    });
    let large_matte_frames =
        write_rgba_sequences_with_extent(&large_matte_pattern, 2, 23, 9, |x, y, frame| {
            [
                (x * 13 + frame * 29) as u8,
                (y * 31 + frame * 7) as u8,
                (x * 11 + y * 17) as u8,
                [0, 96, 160, 255][(x + y + frame) as usize % 4],
            ]
        });
    let base = base_pattern.to_string_lossy().into_owned();
    let foreground = foreground_pattern.to_string_lossy().into_owned();
    let config = Blend::new(BlendMode::Normal, 1.0).unwrap();
    let cases = [
        (
            "native",
            BlendMaskFit::Native,
            2,
            -1,
            &matte_pattern,
            &matte_frames,
            7,
            5,
        ),
        (
            "contain",
            BlendMaskFit::Contain,
            2,
            -1,
            &matte_pattern,
            &matte_frames,
            7,
            5,
        ),
        (
            "cover",
            BlendMaskFit::Cover,
            -3,
            1,
            &large_matte_pattern,
            &large_matte_frames,
            23,
            9,
        ),
        (
            "stretch",
            BlendMaskFit::Stretch,
            1,
            0,
            &large_matte_pattern,
            &large_matte_frames,
            23,
            9,
        ),
    ];
    for (name, fit, offset_x, offset_y, matte_pattern, matte_frames, matte_width, matte_height) in
        cases
    {
        let output_pattern = temp.path().join(format!("fit-{name}-%03d.png"));
        let matte = matte_pattern.to_string_lossy().into_owned();
        let output = output_pattern.to_string_lossy().into_owned();
        let fit_name = match fit {
            BlendMaskFit::Native => "native",
            BlendMaskFit::Contain => "contain",
            BlendMaskFit::Cover => "cover",
            BlendMaskFit::Stretch => "stretch",
        };
        let graph = format!(
            "[base][foreground][matte]blend=mode=normal:mask-fit={fit_name}:mask-x={offset_x}:mask-y={offset_y}[blend];[blend]sobel[out]"
        );
        let result = run_mforge(&[
            "-i",
            &format!("base={base}"),
            "-i",
            &format!("foreground={foreground}"),
            "-i",
            &format!("matte={matte}"),
            "-filter-complex",
            &graph,
            "-map",
            "[out]",
            "-o",
            &output,
        ]);
        if skip_if_gpu_unavailable(&result, "differently sized matte Blend") {
            return;
        }
        let text = output_text(&result);
        assert!(
            result.status.success(),
            "{fit_name} matte fit should execute on GPU:\n{text}"
        );

        let mut rendered = sequence(&output_pattern);
        let mut maximum_error = 0_u8;
        for frame_index in 0..2 {
            let actual = rendered
                .next_envelope()
                .unwrap()
                .expect("output frame should exist");
            assert_eq!(actual.index, frame_index as u64);
            assert_eq!(actual.pts_seconds, frame_index as f64 / 4.0);
            let descriptor = actual.descriptor().unwrap();
            assert_eq!(descriptor.image.extent.width, 17);
            assert_eq!(descriptor.image.extent.height, 13);
            let mut masked_foreground = foreground_frames[frame_index].clone();
            apply_matte_fit_reference(
                &mut masked_foreground,
                &matte_frames[frame_index],
                17,
                13,
                matte_width,
                matte_height,
                fit,
                offset_x,
                offset_y,
            );
            let blended = blend_rgba8(
                &base_frames[frame_index],
                &masked_foreground,
                17,
                13,
                config,
            )
            .unwrap();
            let expected = sobel_rgba8(&blended, 17, 13).unwrap();
            let actual = actual.packed().unwrap();
            for (byte_index, (expected, actual)) in expected.iter().zip(&actual.pixels).enumerate()
            {
                maximum_error = maximum_error.max(expected.abs_diff(*actual));
                assert!(
                    expected.abs_diff(*actual) <= 3,
                    "{fit_name} frame {frame_index}, byte {byte_index}: expected {expected}, got {actual}; max observed error {maximum_error}"
                );
            }
        }
        assert!(rendered.next_envelope().unwrap().is_none());
        eprintln!(
            "{fit_name} matte GPU oracle max byte error: {maximum_error}; output 17x13, matte {matte_width}x{matte_height}, 2 frames"
        );
    }
}

#[test]
fn executes_single_pixel_native_matte_without_out_of_bounds_sampling() {
    let temp = TestDirectory::new();
    let base_pattern = temp.path().join("single-base-%03d.png");
    let foreground_pattern = temp.path().join("single-foreground-%03d.png");
    let matte_pattern = temp.path().join("single-matte-%03d.png");
    let output_pattern = temp.path().join("single-output-%03d.png");
    let base =
        write_rgba_sequences_with_extent(&base_pattern, 1, 1, 1, |_, _, _| [20, 70, 130, 255]);
    let mut foreground =
        write_rgba_sequences_with_extent(&foreground_pattern, 1, 1, 1, |_, _, _| {
            [200, 90, 10, 177]
        });
    let matte =
        write_rgba_sequences_with_extent(&matte_pattern, 1, 1, 1, |_, _, _| [255, 3, 127, 128]);
    let base_path = base_pattern.to_string_lossy().into_owned();
    let foreground_path = foreground_pattern.to_string_lossy().into_owned();
    let matte_path = matte_pattern.to_string_lossy().into_owned();
    let output_path = output_pattern.to_string_lossy().into_owned();
    let result = run_mforge(&[
        "-i",
        &format!("base={base_path}"),
        "-i",
        &format!("foreground={foreground_path}"),
        "-i",
        &format!("matte={matte_path}"),
        "--fps",
        "4/1",
        "-filter-complex",
        "[base][foreground][matte]blend=mode=normal:mask-fit=native[out]",
        "-map",
        "[out]",
        "-o",
        &output_path,
    ]);
    if skip_if_gpu_unavailable(&result, "single pixel fitted matte") {
        return;
    }
    assert!(
        result.status.success(),
        "1x1 matte should execute without an invalid texture coordinate:\n{}",
        output_text(&result)
    );
    apply_matte_fit_reference(
        &mut foreground[0],
        &matte[0],
        1,
        1,
        1,
        1,
        BlendMaskFit::Native,
        0,
        0,
    );
    let expected = blend_rgba8(
        &base[0],
        &foreground[0],
        1,
        1,
        Blend::new(BlendMode::Normal, 1.0).unwrap(),
    )
    .unwrap();
    let frame = sequence(&output_pattern)
        .next_envelope()
        .unwrap()
        .expect("1x1 output frame should exist");
    let actual = frame.packed().unwrap();
    assert_eq!(actual.pixels, expected, "1x1 fitted matte output bytes");
}

#[test]
fn fused_matte_sampling_preserves_every_standalone_blend_mode() {
    let temp = TestDirectory::new();
    let base_pattern = temp.path().join("modes-base-%03d.png");
    let foreground_pattern = temp.path().join("modes-foreground-%03d.png");
    let matte_pattern = temp.path().join("modes-matte-%03d.png");
    let output_pattern = temp.path().join("modes-output-%03d.png");
    let base_frames = write_rgba_sequences(&base_pattern, 1, |x, y, _| {
        [
            (x * 17 + y * 3) as u8,
            (x * 5 + y * 19) as u8,
            (x * 11 + y * 7) as u8,
            255,
        ]
    });
    let foreground_frames = write_rgba_sequences(&foreground_pattern, 1, |x, y, _| {
        [
            (240 - x * 9) as u8,
            (y * 13 + 17) as u8,
            (x * 3 + y * 23) as u8,
            1 + ((x * 29 + y * 31) % 255) as u8,
        ]
    });
    let matte_frames = write_rgba_sequences(&matte_pattern, 1, |x, y, _| {
        [
            (x * 7) as u8,
            (y * 11) as u8,
            (x * 13 + y * 5) as u8,
            [0, 64, 128, 192, 255][(x + 2 * y) as usize % 5],
        ]
    });
    let modes = [
        ("normal", BlendMode::Normal),
        ("dissolve", BlendMode::Dissolve),
        ("behind", BlendMode::Behind),
        ("clear", BlendMode::Clear),
        ("add", BlendMode::Add),
        ("multiply", BlendMode::Multiply),
        ("screen", BlendMode::Screen),
        ("darken", BlendMode::Darken),
        ("lighten", BlendMode::Lighten),
        ("color-burn", BlendMode::ColorBurn),
        ("linear-burn", BlendMode::LinearBurn),
        ("darker-color", BlendMode::DarkerColor),
        ("color-dodge", BlendMode::ColorDodge),
        ("linear-dodge", BlendMode::LinearDodge),
        ("lighter-color", BlendMode::LighterColor),
        ("overlay", BlendMode::Overlay),
        ("soft-light", BlendMode::SoftLight),
        ("hard-light", BlendMode::HardLight),
        ("vivid-light", BlendMode::VividLight),
        ("linear-light", BlendMode::LinearLight),
        ("pin-light", BlendMode::PinLight),
        ("hard-mix", BlendMode::HardMix),
        ("difference", BlendMode::Difference),
        ("exclusion", BlendMode::Exclusion),
        ("subtract", BlendMode::Subtract),
        ("divide", BlendMode::Divide),
        ("hue", BlendMode::Hue),
        ("saturation", BlendMode::Saturation),
        ("color", BlendMode::Color),
        ("luminosity", BlendMode::Luminosity),
    ];
    let mut expression = String::new();
    for (index, (mode_name, _)) in modes.iter().enumerate() {
        if index != 0 {
            expression.push(';');
        }
        let foreground = if index == 0 {
            "foreground".to_owned()
        } else {
            format!("blend-{}", index - 1)
        };
        let output = format!("blend-{index}");
        expression.push_str(&format!(
            "[base][{foreground}][matte]blend=mode={mode_name}:opacity=0.73:mask-fit=native[{output}]"
        ));
    }
    let base_path = base_pattern.to_string_lossy().into_owned();
    let foreground_path = foreground_pattern.to_string_lossy().into_owned();
    let matte_path = matte_pattern.to_string_lossy().into_owned();
    let output_path = output_pattern.to_string_lossy().into_owned();
    let result = run_mforge(&[
        "-i",
        &format!("base={base_path}"),
        "-i",
        &format!("foreground={foreground_path}"),
        "-i",
        &format!("matte={matte_path}"),
        "--fps",
        "4/1",
        "-filter-complex",
        &expression,
        "-map",
        "[blend-29]",
        "-o",
        &output_path,
    ]);
    if skip_if_gpu_unavailable(&result, "fused matte all-mode Blend") {
        return;
    }
    assert!(
        result.status.success(),
        "fused matte graph should execute every standalone blend mode:\n{}",
        output_text(&result)
    );

    let mut expected = foreground_frames[0].clone();
    for (_, mode) in modes {
        apply_matte_fit_reference(
            &mut expected,
            &matte_frames[0],
            17,
            13,
            17,
            13,
            BlendMaskFit::Native,
            0,
            0,
        );
        expected = blend_rgba8(
            &base_frames[0],
            &expected,
            17,
            13,
            Blend::new(mode, 0.73).unwrap(),
        )
        .unwrap();
    }
    let frame = sequence(&output_pattern)
        .next_envelope()
        .unwrap()
        .expect("all-mode output frame should exist");
    let actual = frame.packed().unwrap();
    for (index, (expected, actual)) in expected.iter().zip(&actual.pixels).enumerate() {
        assert!(
            expected.abs_diff(*actual) <= 3,
            "fused all-mode byte {index}: expected {expected}, got {actual}"
        );
    }
}

fn write_rgba_sequences_with_extent(
    pattern: &Path,
    frames: usize,
    width: u32,
    height: u32,
    pixel: impl Fn(u32, u32, u32) -> [u8; 4],
) -> Vec<Vec<u8>> {
    let mut all = Vec::with_capacity(frames);
    for frame in 0..frames {
        let mut pixels = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                pixels.extend_from_slice(&pixel(x, y, frame as u32));
            }
        }
        let path = PathBuf::from(
            pattern
                .to_string_lossy()
                .replace("%03d", &format!("{:03}", frame + 1)),
        );
        image::save_buffer(path, &pixels, width, height, image::ColorType::Rgba8)
            .expect("RGBA fixture frame should save");
        all.push(pixels);
    }
    all
}

#[allow(clippy::too_many_arguments)]
fn apply_matte_fit_reference(
    foreground: &mut [u8],
    matte: &[u8],
    output_width: u32,
    output_height: u32,
    matte_width: u32,
    matte_height: u32,
    fit: BlendMaskFit,
    offset_x: i32,
    offset_y: i32,
) {
    let output_scale_x = f64::from(output_width) / f64::from(matte_width);
    let output_scale_y = f64::from(output_height) / f64::from(matte_height);
    let (scale_x, scale_y) = match fit {
        BlendMaskFit::Native => (1.0, 1.0),
        BlendMaskFit::Contain => {
            let scale = output_scale_x.min(output_scale_y);
            (scale, scale)
        }
        BlendMaskFit::Cover => {
            let scale = output_scale_x.max(output_scale_y);
            (scale, scale)
        }
        BlendMaskFit::Stretch => (output_scale_x, output_scale_y),
    };
    let fitted_width = f64::from(matte_width) * scale_x;
    let fitted_height = f64::from(matte_height) * scale_y;
    let origin_x = (f64::from(output_width) - fitted_width) * 0.5 + f64::from(offset_x);
    let origin_y = (f64::from(output_height) - fitted_height) * 0.5 + f64::from(offset_y);
    for y in 0..output_height {
        for x in 0..output_width {
            let destination_x = f64::from(x) + 0.5;
            let destination_y = f64::from(y) + 0.5;
            let alpha = if destination_x < origin_x
                || destination_y < origin_y
                || destination_x >= origin_x + fitted_width
                || destination_y >= origin_y + fitted_height
            {
                0.0
            } else {
                let source_x = ((destination_x - origin_x) / scale_x - 0.5)
                    .clamp(0.0, f64::from(matte_width - 1));
                let source_y = ((destination_y - origin_y) / scale_y - 0.5)
                    .clamp(0.0, f64::from(matte_height - 1));
                let x0 = source_x.floor() as u32;
                let y0 = source_y.floor() as u32;
                let x1 = (x0 + 1).min(matte_width - 1);
                let y1 = (y0 + 1).min(matte_height - 1);
                let tx = source_x - f64::from(x0);
                let ty = source_y - f64::from(y0);
                let sample = |sample_x: u32, sample_y: u32| {
                    f64::from(matte[((sample_y * matte_width + sample_x) * 4 + 3) as usize]) / 255.0
                };
                let top = sample(x0, y0) * (1.0 - tx) + sample(x1, y0) * tx;
                let bottom = sample(x0, y1) * (1.0 - tx) + sample(x1, y1) * tx;
                top * (1.0 - ty) + bottom * ty
            };
            let alpha_index = ((y * output_width + x) * 4 + 3) as usize;
            foreground[alpha_index] = (f64::from(foreground[alpha_index]) * alpha).round() as u8;
        }
    }
}

fn write_rgba_sequences(
    pattern: &Path,
    frames: usize,
    pixel: impl Fn(u32, u32, u32) -> [u8; 4],
) -> Vec<Vec<u8>> {
    const WIDTH: u32 = 17;
    const HEIGHT: u32 = 13;
    let mut all = Vec::with_capacity(frames);
    for frame in 0..frames {
        let mut pixels = Vec::with_capacity((WIDTH * HEIGHT * 4) as usize);
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                pixels.extend_from_slice(&pixel(x, y, frame as u32));
            }
        }
        let path = PathBuf::from(
            pattern
                .to_string_lossy()
                .replace("%03d", &format!("{:03}", frame + 1)),
        );
        image::save_buffer(path, &pixels, WIDTH, HEIGHT, image::ColorType::Rgba8)
            .expect("RGBA fixture frame should save");
        all.push(pixels);
    }
    all
}

fn create_constant_input_sequence(pattern: &Path, rgba: [u8; 4], frame_count: usize) {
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
            "4",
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
        .expect("FFmpeg CLI is required to create the PNG sequence fixture");
    let mut stdin = child.stdin.take().expect("FFmpeg stdin should be piped");
    let pixels = rgba.repeat(17 * 13 * 4);
    for _ in 0..frame_count {
        stdin
            .write_all(&pixels)
            .expect("FFmpeg should accept fixture pixels");
    }
    drop(stdin);
    let output = child
        .wait_with_output()
        .expect("FFmpeg fixture should finish");
    assert!(
        output.status.success(),
        "FFmpeg should encode fixture: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn encode_rgba_video(pattern: &Path, output: &Path, frame_count: usize, setpts: Option<&str>) {
    let mut command = Command::new("ffmpeg");
    command.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-framerate",
        "4",
        "-start_number",
        "1",
        "-i",
    ]);
    command.arg(pattern);
    if let Some(setpts) = setpts {
        command.args(["-vf", setpts, "-fps_mode", "vfr", "-enc_time_base", "1/4"]);
    } else {
        command.args(["-frames:v", &frame_count.to_string()]);
    }
    let encoded = command
        .args(["-c:v", "ffv1", "-pix_fmt", "rgba"])
        .arg(output)
        .output()
        .expect("FFmpeg should encode the lossless RGBA video fixture");
    assert!(
        encoded.status.success(),
        "FFmpeg should encode the video fixture: {}",
        String::from_utf8_lossy(&encoded.stderr)
    );
}

fn ffprobe_duration(path: &Path) -> f64 {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nw=1:nk=1",
        ])
        .arg(path)
        .output()
        .expect("FFprobe should inspect the lossless video fixture");
    assert!(
        output.status.success(),
        "FFprobe should report fixture duration: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout)
        .trim()
        .parse()
        .expect("fixture duration should be numeric")
}

#[test]
fn rejects_unequal_sequence_lengths_without_publishing_a_partial_output() {
    let temp = TestDirectory::new();
    let primary_pattern = temp.path().join("long-primary-%03d.png");
    let secondary_pattern = temp.path().join("short-secondary-%03d.png");
    let output_pattern = temp.path().join("incomplete-%03d.png");
    create_odd_sized_input_sequence(&primary_pattern);
    create_constant_input_sequence(&secondary_pattern, [19, 37, 83, 211], 3);
    let primary = primary_pattern.to_string_lossy().into_owned();
    let secondary = secondary_pattern.to_string_lossy().into_owned();
    let output_path = output_pattern.to_string_lossy().into_owned();
    let expression = "[primary][secondary]shuffle=red=secondary.blue:green=primary.green:blue=secondary.red:alpha=primary.alpha[out]";
    let output = run_mforge(&[
        "-i",
        &format!("primary={primary}"),
        "-i",
        &format!("secondary={secondary}"),
        "--fps",
        "4/1",
        "-filter-complex",
        expression,
        "-map",
        "[out]",
        "-o",
        &output_path,
    ]);
    if skip_if_gpu_unavailable(&output, "unequal-sequence Shuffle preflight") {
        return;
    }
    let text = output_text(&output);
    assert!(
        !output.status.success(),
        "unequal sequence lengths must fail: {text}"
    );
    assert!(
        text.contains("different frame counts"),
        "diagnostic must describe timeline mismatch: {text}"
    );
    assert!(
        !output_pattern.with_file_name("incomplete-001.png").exists(),
        "failed jobs must not publish partial sequence files"
    );
    assert!(
        !output_pattern.with_file_name("incomplete-003.png").exists(),
        "failed jobs must not publish the last matched frame"
    );
}
