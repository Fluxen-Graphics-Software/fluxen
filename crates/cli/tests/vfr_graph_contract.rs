#![cfg(feature = "media")]

use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    sync::atomic::{AtomicU64, Ordering},
};

use motionforge::{
    algorithms::{Blend, BlendMode, Exposure, blend_rgba8, exposure_rgba8},
    io::{FrameRate, FrameSequence, FrameStream, Input, PixelFormat},
};
use serde_json::Value;

const WIDTH: u32 = 17;
const HEIGHT: u32 = 13;
const PRIMARY_CLOCK: &str = "setts=pts='if(eq(N,0),80,if(eq(N,1),200,500))':dts='if(eq(N,0),80,if(eq(N,1),200,500))':duration='if(eq(N,0),120,if(eq(N,1),300,210))'";
static FIXTURE_NUMBER: AtomicU64 = AtomicU64::new(0);

struct FixtureDirectory(PathBuf);

impl FixtureDirectory {
    fn new() -> Self {
        let number = FIXTURE_NUMBER.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("mforge-vfr-graph-{}-{number}", std::process::id()));
        fs::create_dir(&path).expect("create VFR graph test directory");
        Self(path)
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

fn pixels(seed: u8) -> Vec<u8> {
    (0..WIDTH * HEIGHT)
        .flat_map(|index| {
            [
                seed + (index % 23) as u8,
                seed + (index % 37) as u8,
                seed + (index % 47) as u8,
                112 + (index % 128) as u8,
            ]
        })
        .collect()
}

fn diagnostic(output: &Output) -> String {
    format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn assert_success(output: &Output, step: &str) {
    assert!(output.status.success(), "{step}: {}", diagnostic(output));
}

fn write_fixture(
    directory: &FixtureDirectory,
    name: &str,
    frames: &[Vec<u8>],
    packet_transform: &str,
) -> PathBuf {
    let raw_output = directory.file(&format!("{name}-cfr.mkv"));
    let extent = format!("{WIDTH}x{HEIGHT}");
    let mut encoder = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgba",
            "-video_size",
            &extent,
            "-framerate",
            "25",
            "-i",
            "pipe:0",
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "bgra",
        ])
        .arg(&raw_output)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start the lossless FFmpeg fixture encoder");
    let mut pipe = encoder.stdin.take().expect("raw RGBA fixture stdin");
    for frame in frames {
        pipe.write_all(frame)
            .expect("encode raw RGBA fixture frame");
    }
    drop(pipe);
    assert_success(
        &encoder.wait_with_output().unwrap(),
        "encode raw RGBA fixture",
    );

    let vfr_output = directory.file(&format!("{name}.mkv"));
    let remux = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(&raw_output)
        .args(["-map", "0:v", "-c", "copy", "-bsf:v", packet_transform])
        .arg(&vfr_output)
        .output()
        .expect("start the FFmpeg fixture remuxer");
    assert_success(&remux, "write exact synthetic VFR packets");
    vfr_output
}

fn packet_probe(path: &Path) -> Value {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts,dts,duration:stream=time_base,codec_name:format=start_time,duration",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .expect("inspect VFR packets with ffprobe");
    assert_success(&output, "inspect VFR output");
    serde_json::from_slice(&output.stdout).expect("ffprobe JSON")
}

fn assert_timing(path: &Path, expected_packets: &[(i64, i64)], expected_end: &str) {
    let probe = packet_probe(path);
    let packets = probe["packets"].as_array().expect("video packet array");
    assert_eq!(packets.len(), expected_packets.len(), "{path:?}: {probe}");
    for (packet, &(pts, duration)) in packets.iter().zip(expected_packets) {
        assert_eq!(packet["pts"], pts, "{path:?}: {packet}");
        assert_eq!(packet["dts"], pts, "{path:?}: {packet}");
        assert_eq!(packet["duration"], duration, "{path:?}: {packet}");
    }
    assert_eq!(
        probe["streams"][0]["time_base"], "1/1000",
        "{path:?}: {probe}"
    );
    assert_eq!(
        probe["streams"][0]["codec_name"], "ffv1",
        "{path:?}: {probe}"
    );
    assert_eq!(
        probe["format"]["start_time"], "0.080000",
        "{path:?}: {probe}"
    );
    assert_eq!(
        probe["format"]["duration"], expected_end,
        "{path:?}: {probe}"
    );
}

#[test]
fn vfr_graph_preserves_primary_clock_pixels_and_trimmed_endpoint() {
    let directory = FixtureDirectory::new();
    let primary_frames = [pixels(12), pixels(26), pixels(40)];
    let overlay_frames = [pixels(29), pixels(43), pixels(57)];
    let primary = write_fixture(&directory, "primary", &primary_frames, PRIMARY_CLOCK);
    assert_timing(&primary, &[(80, 120), (200, 300), (500, 210)], "0.710000");
    let overlay = write_fixture(
        &directory,
        "overlay",
        &overlay_frames,
        "setts=pts='if(eq(N,0),0,if(eq(N,1),160,480))':dts='if(eq(N,0),0,if(eq(N,1),160,480))':duration='if(eq(N,0),160,if(eq(N,1),320,120))'",
    );
    let blend = Blend::new(BlendMode::Normal, 0.5).unwrap();
    let exposure = Exposure::new(0.5).unwrap();
    for (policy, terminal_duration, absolute_end) in
        [("hold", 210, "0.710000"), ("trim", 100, "0.600000")]
    {
        let target = directory.file(&format!("result-{policy}.mkv"));
        let mut command = Command::new(env!("CARGO_BIN_EXE_mforge"));
        if cfg!(target_os = "macos") {
            command.env("WGPU_BACKEND", "metal");
        }
        let output = command
            .args([
                "--vfr",
                "-i",
                &format!("base={}", primary.display()),
                "-i",
                &format!("over={}", overlay.display()),
                "--input-policy",
                &format!("over={policy}"),
                "--filter-complex",
                "[base][over]blend=mode=normal:opacity=0.5[composite];[composite]exposure=stops=0.5[out]",
                "-map",
                "[out]",
                "-o",
            ])
            .arg(&target)
            .output()
            .expect("run mforge VFR graph");
        if !output.status.success()
            && std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1")
        {
            let text = diagnostic(&output).to_ascii_lowercase();
            if text.contains("no adapter") || text.contains("failed to find a suitable adapter") {
                eprintln!("SKIP VFR graph on {policy}: GPU unavailable: {text}");
                return;
            }
        }
        assert_success(&output, "render exact-clock VFR graph");
        assert_timing(
            &target,
            &[(80, 120), (200, 300), (500, terminal_duration)],
            absolute_end,
        );

        let mut decoded =
            FrameSequence::open_with_format(Input::video(&target), PixelFormat::Rgba8, None)
                .expect("open published lossless VFR artifact");
        for (index, pts_seconds) in [0.08, 0.2, 0.5].into_iter().enumerate() {
            let frame = decoded
                .next_envelope()
                .expect("decode published VFR graph")
                .expect("one frame per primary sample");
            assert_eq!(frame.index, index as u64, "{policy}");
            assert_eq!(frame.pts_seconds, pts_seconds, "{policy}, frame {index}");
            let packed = frame.packed().expect("RGBA8 output");
            assert_eq!((packed.width, packed.height), (WIDTH, HEIGHT));
            let composite = blend_rgba8(
                &primary_frames[index],
                &overlay_frames[index],
                WIDTH,
                HEIGHT,
                blend,
            )
            .expect("CPU blend at primary PTS");
            let expected = exposure_rgba8(&composite, WIDTH, HEIGHT, exposure).unwrap();
            assert_eq!(packed.pixels.len(), expected.len());
            for (byte, (&actual, &expected)) in packed.pixels.iter().zip(&expected).enumerate() {
                assert!(
                    actual.abs_diff(expected) <= 3,
                    "{policy}, frame {index}, byte {byte}: GPU={actual}, CPU={expected}"
                );
            }
        }
        assert!(
            decoded.next_envelope().unwrap().is_none(),
            "{policy}: extra decoded frame"
        );
    }
    let staged = fs::read_dir(&directory.0)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .any(|name| name.to_string_lossy().contains(".mforge-"));
    assert!(!staged, "successful outputs must leave no staging files");
}

#[test]
fn vfr_graph_rejects_unsupported_container_before_touching_destination() {
    let directory = FixtureDirectory::new();
    let target = directory.file("existing.mp4");
    let existing = b"existing output must survive invalid VFR destination";
    fs::write(&target, existing).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_mforge"))
        .args([
            "--vfr",
            "-i",
            "base=deliberately-missing.mkv",
            "--filter-complex",
            "[base]exposure=stops=0[out]",
            "-map",
            "[out]",
            "-o",
        ])
        .arg(&target)
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .output()
        .expect("run VFR destination preflight");
    assert!(!output.status.success(), "MP4 VFR target must be rejected");
    let text = diagnostic(&output).to_ascii_lowercase();
    assert!(text.contains("mkv") || text.contains("matroska"), "{text}");
    assert_eq!(fs::read(&target).unwrap(), existing);
    let names = fs::read_dir(&directory.0)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        ["existing.mp4"],
        "preflight must leave no staged files"
    );
}

fn fanout_command() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mforge"));
    command.args(["--vfr", "--audio", "none"]);
    if cfg!(target_os = "macos") {
        command.env("WGPU_BACKEND", "metal");
    }
    command
}

fn fanout_gpu_unavailable(output: &Output) -> bool {
    let text = diagnostic(output).to_ascii_lowercase();
    let unavailable = !output.status.success()
        && std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1")
        && [
            "no adapter",
            "failed to find a suitable adapter",
            "failed to acquire a gpu adapter:",
            "no suitable gpu adapters",
        ]
        .iter()
        .any(|message| text.contains(message));
    if unavailable {
        eprintln!("SKIP native VFR fan-out: GPU unavailable: {text}");
    }
    unavailable
}

fn assert_fanout_pixels(
    output: Input,
    primary_frames: &[Vec<u8>],
    stops: f32,
    video: bool,
    branch: &str,
) {
    let mut decoded = FrameSequence::open_with_format(output, PixelFormat::Rgba8, None).unwrap();
    for (index, (&pts, source)) in [0.08, 0.2, 0.5].iter().zip(primary_frames).enumerate() {
        let frame = decoded
            .next_envelope()
            .unwrap()
            .unwrap_or_else(|| panic!("{branch}: missing frame {index}"));
        if video {
            assert_eq!(frame.index, index as u64, "{branch}");
            assert_eq!(frame.pts_seconds, pts, "{branch} frame {index}");
        }
        let packed = frame.packed().unwrap();
        assert_eq!((packed.width, packed.height), (WIDTH, HEIGHT), "{branch}");
        let expected = exposure_rgba8(source, WIDTH, HEIGHT, Exposure::new(stops).unwrap())
            .expect("calculate the independent CPU exposure reference");
        assert_eq!(packed.pixels.len(), expected.len(), "{branch}");
        for (byte, (&actual, &expected)) in packed.pixels.iter().zip(&expected).enumerate() {
            assert!(
                actual.abs_diff(expected) <= 3,
                "{branch} frame {index} byte {byte}: GPU={actual}, CPU={expected}"
            );
        }
    }
    assert!(
        decoded.next_envelope().unwrap().is_none(),
        "{branch} extra frame"
    );
}

fn assert_no_fanout_stages(directory: &FixtureDirectory) {
    let stages = fs::read_dir(&directory.0)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .filter(|name| name.to_string_lossy().contains(".mforge-"))
        .collect::<Vec<_>>();
    assert!(stages.is_empty(), "private stages remain: {stages:?}");
}

#[test]
fn vfr_fanout_uses_one_exact_clock_for_distinct_videos_and_png_sequence() {
    let directory = FixtureDirectory::new();
    let frames = [pixels(12), pixels(26), pixels(40)];
    let primary = write_fixture(&directory, "primary", &frames, PRIMARY_CLOCK);
    let intervals = [(80, 120), (200, 300), (500, 210)];
    assert_timing(&primary, &intervals, "0.710000");
    let brighter = directory.file("brighter.mkv");
    let darker = directory.file("darker.mkv");
    let sequence = directory.file("plates").join("frame-%03d.png");
    let output = fanout_command()
        .args([
            "-i",
            &format!("base={}", primary.display()),
            "--filter-complex",
            "[base]exposure=stops=0[plate];[base]exposure=stops=-0.5[dark];[base]exposure=stops=0.5[light]",
            "--map",
            "[light]",
            "--map",
            "[plate]",
            "--map",
            "[dark]",
            "-o",
        ])
        .arg(&brighter)
        .arg("-o")
        .arg(&sequence)
        .arg("-o")
        .arg(&darker)
        .output()
        .expect("run a VFR graph with two videos and one PNG sequence");
    if fanout_gpu_unavailable(&output) {
        return;
    }
    assert_success(
        &output,
        "fan out one VFR clock to three mapped destinations",
    );

    assert_timing(&brighter, &intervals, "0.710000");
    assert_timing(&darker, &intervals, "0.710000");
    assert_fanout_pixels(Input::video(&brighter), &frames, 0.5, true, "light");
    assert_fanout_pixels(Input::video(&darker), &frames, -0.5, true, "dark");
    for ordinal in 1..=3 {
        assert!(
            sequence
                .with_file_name(format!("frame-{ordinal:03}.png"))
                .is_file(),
            "missing PNG ordinal {ordinal}"
        );
    }
    assert_fanout_pixels(
        Input::sequence(&sequence, FrameRate::new(25, 1).unwrap(), 1),
        &frames,
        0.0,
        false,
        "plate",
    );
    assert_no_fanout_stages(&directory);
}

#[test]
fn vfr_fanout_refuses_to_publish_after_a_native_off_grid_finish() {
    let directory = FixtureDirectory::new();
    let primary = write_fixture(
        &directory,
        "primary",
        &[pixels(12), pixels(26), pixels(40)],
        PRIMARY_CLOCK,
    );
    let off_grid = directory.file("off-grid.mp4");
    let encoded = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:s=17x13:r=7,format=rgb24",
            "-frames:v",
            "4",
            "-c:v",
            "libx264rgb",
        ])
        .arg(&off_grid)
        .output()
        .expect("generate an MP4 source ending at four sevenths of a second");
    assert_success(&encoded, "encode a fractional-millisecond trim fixture");
    let input = FrameSequence::open_with_format(Input::video(&off_grid), PixelFormat::Rgba8, None)
        .expect("open the native trim fixture");
    let end = input.source_end_pts_seconds().expect("exact MP4 endpoint");
    assert!((end - 4.0 / 7.0).abs() < 1e-9, "{end}");

    let sequence = directory.file("unpublished").join("frame-%03d.png");
    let video = directory.file("unpublished.mkv");
    let output = fanout_command()
        .args([
            "-i",
            &format!("base={}", primary.display()),
            "-i",
            &format!("cut={}", off_grid.display()),
            "--input-policy",
            "cut=trim",
            "--filter-complex",
            "[base]exposure=stops=0[plate];[base][cut]blend=mode=normal:opacity=0.5[video]",
            "--map",
            "[plate]",
            "--map",
            "[video]",
            "-o",
        ])
        .arg(&sequence)
        .arg("-o")
        .arg(&video)
        .output()
        .expect("exercise native delayed VFR finalization failure");
    if fanout_gpu_unavailable(&output) {
        return;
    }
    let failure = diagnostic(&output);
    assert!(!output.status.success(), "accepted off-grid final endpoint");
    assert!(failure.contains("millisecond grid"), "{failure}");
    assert!(!sequence.parent().unwrap().exists());
    assert!(!video.exists());
    assert_no_fanout_stages(&directory);
}
