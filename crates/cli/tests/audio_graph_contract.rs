#![cfg(feature = "media")]

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

use serde_json::Value;

static NEXT_DIRECTORY_ID: AtomicU64 = AtomicU64::new(0);

struct FixtureDirectory(PathBuf);

impl FixtureDirectory {
    fn new() -> Self {
        let id = NEXT_DIRECTORY_ID.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("mforge-audio-graph-{}-{id}", std::process::id()));
        fs::create_dir(&path).expect("reserve audio graph fixture directory");
        Self(path)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn assert_no_staging(&self, expected: &[&str]) {
        let mut actual = fs::read_dir(&self.0)
            .expect("read audio graph fixture directory")
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        actual.sort();
        let mut expected = expected.to_vec();
        expected.sort();
        assert_eq!(actual, expected, "unpublished stages must be removed");
    }
}

impl Drop for FixtureDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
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

fn fixture(path: &Path, video_color: &str, audio: Option<(u32, &str)>) {
    let signal = format!("color={video_color}:s=16x16:r=4:d=1");
    let mut ffmpeg = Command::new("ffmpeg");
    ffmpeg.args(["-nostdin", "-v", "error", "-f", "lavfi", "-i", &signal]);
    if let Some((frequency, origin)) = audio {
        let tone = format!("sine={frequency}:r=48000:d=1");
        let audio_clock = format!("asetnsamples=n=480:p=1,asetpts=PTS+{origin}/TB");
        ffmpeg.args([
            "-f",
            "lavfi",
            "-i",
            &tone,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-af",
            &audio_clock,
            "-c:a",
            "pcm_s16le",
        ]);
    }
    let output = ffmpeg
        .args([
            "-vf",
            "setpts=PTS+2/TB",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "ffv1",
        ])
        .arg(path)
        .output()
        .expect("start the FFmpeg encoded video/audio fixture");
    assert_success(&output, "generate native encoded source");
}

fn graph_command(base: &Path, secondary: &Path, output: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mforge"));
    command
        .args([
            "-i",
            &format!("base={}", base.display()),
            "-i",
            &format!("over={}", secondary.display()),
            "--input-policy",
            "over=hold",
            "--filter-complex",
            "[base][over]blend=mode=normal:opacity=0.5[out]",
            "-map",
            "[out]",
            "-o",
        ])
        .arg(output);
    command
}

fn probe(path: &Path, selector: Option<&str>, entries: &str) -> Value {
    let mut command = Command::new("ffprobe");
    command.args([
        "-v",
        "error",
        "-show_entries",
        entries,
        "-show_data_hash",
        "sha256",
    ]);
    if let Some(selector) = selector {
        command.args(["-select_streams", selector]);
    }
    let output = command
        .args(["-of", "json"])
        .arg(path)
        .output()
        .expect("start ffprobe");
    assert_success(&output, "inspect native timing and packet hashes");
    serde_json::from_slice(&output.stdout).expect("parse ffprobe packet metadata")
}

#[derive(Debug, PartialEq, Eq)]
struct AudioPacket {
    pts: i64,
    dts: i64,
    duration: i64,
    payload_hash: String,
}

fn audio_packets(path: &Path) -> Vec<AudioPacket> {
    let inspected = probe(
        path,
        Some("a:0"),
        "packet=pts,dts,duration,data_hash:stream=time_base,codec_name,sample_rate,channels",
    );
    let stream = &inspected["streams"][0];
    assert_eq!(stream["time_base"], "1/1000", "{path:?}: {stream}");
    assert_eq!(stream["codec_name"], "pcm_s16le", "{path:?}: {stream}");
    assert_eq!(stream["sample_rate"], "48000", "{path:?}: {stream}");
    assert_eq!(stream["channels"], 1, "{path:?}: {stream}");
    inspected["packets"]
        .as_array()
        .expect("selected PCM packet array")
        .iter()
        .map(|packet| AudioPacket {
            pts: packet["pts"].as_i64().expect("PCM packet PTS"),
            dts: packet["dts"].as_i64().expect("PCM packet DTS"),
            duration: packet["duration"].as_i64().expect("PCM packet duration"),
            payload_hash: packet["data_hash"]
                .as_str()
                .expect("PCM payload hash")
                .to_owned(),
        })
        .collect()
}

fn assert_no_audio(path: &Path) {
    let inspected = probe(path, Some("a"), "stream=codec_type");
    assert_eq!(
        inspected["streams"].as_array().unwrap().len(),
        0,
        "{path:?}"
    );
}

fn assert_cfr_video(path: &Path) {
    let inspected = probe(
        path,
        Some("v:0"),
        "packet=pts,duration:stream=time_base:format=start_time,duration",
    );
    assert_eq!(inspected["streams"][0]["time_base"], "1/1000", "{path:?}");
    let mut intervals = inspected["packets"]
        .as_array()
        .expect("four encoded video packets")
        .iter()
        .map(|packet| {
            (
                packet["pts"].as_i64().unwrap(),
                packet["duration"].as_i64().unwrap(),
            )
        })
        .collect::<Vec<_>>();
    intervals.sort_unstable();
    assert_eq!(
        intervals,
        [(0, 250), (250, 250), (500, 250), (750, 250)],
        "{path:?}"
    );
    assert_eq!(inspected["format"]["duration"], "1.000000", "{path:?}");
    let decoded = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_frames",
            "-show_entries",
            "frame=best_effort_timestamp",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .expect("decode staged video for timestamp verification");
    assert_success(&decoded, "verify decoded video origin");
    let decoded: Value = serde_json::from_slice(&decoded.stdout).unwrap();
    let timestamps = decoded["frames"]
        .as_array()
        .unwrap()
        .iter()
        .map(|frame| frame["best_effort_timestamp"].as_i64().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(timestamps, [0, 250, 500, 750], "{path:?}");
}

#[test]
fn audio_graph_selects_default_or_named_pcm_and_preserves_relative_packet_timing() {
    let directory = FixtureDirectory::new();
    let primary = directory.file("primary.mkv");
    let secondary = directory.file("secondary.mkv");
    let silent_primary = directory.file("silent-primary.mkv");
    fixture(&primary, "blue", Some((613, "2.257")));
    fixture(&secondary, "red", Some((1117, "2.132")));
    fixture(&silent_primary, "blue", None);

    for (name, base, flags, source) in [
        (
            "default.mkv",
            primary.as_path(),
            &[][..],
            Some((primary.as_path(), 257, 74)),
        ),
        (
            "named.mkv",
            primary.as_path(),
            &["--audio-input", "over"][..],
            Some((secondary.as_path(), 132, 86)),
        ),
        (
            "muted.mkv",
            primary.as_path(),
            &["--audio", "none"][..],
            None,
        ),
        (
            "silent-default.mkv",
            silent_primary.as_path(),
            &[][..],
            None,
        ),
    ] {
        let path = directory.file(name);
        let mut command = graph_command(base, &secondary, &path);
        if cfg!(target_os = "macos") {
            command.env("WGPU_BACKEND", "metal");
        }
        let output = command
            .args(flags)
            .output()
            .expect("run mforge with audio routing");
        if !output.status.success()
            && std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1")
        {
            let message = diagnostic(&output).to_ascii_lowercase();
            if message.contains("failed to acquire a gpu adapter:")
                || message.contains("no suitable gpu adapters")
                || message.contains("failed to find a suitable adapter")
            {
                eprintln!("SKIP native audio graph: GPU unavailable: {message}");
                return;
            }
        }
        assert_success(&output, name);
        assert_cfr_video(&path);

        if let Some((source_path, first_pts, count)) = source {
            let source_packets = audio_packets(source_path);
            assert!(
                source_packets
                    .iter()
                    .any(|packet| packet.pts < 3000 && packet.pts + packet.duration > 3000),
                "audio fixture must contain a packet overlapping the last video boundary"
            );
            let expected = source_packets
                .into_iter()
                .filter(|packet| packet.pts >= 2000 && packet.pts + packet.duration <= 3000)
                .map(|packet| AudioPacket {
                    pts: packet.pts - 2000,
                    dts: packet.dts - 2000,
                    ..packet
                })
                .collect::<Vec<_>>();
            assert_eq!(
                expected.len(),
                count,
                "{name}: trusted fixture packet count"
            );
            assert_eq!(
                expected[0].pts, first_pts,
                "{name}: source-relative audio delay"
            );
            assert_eq!(
                audio_packets(&path),
                expected,
                "{name}: every retained audio packet"
            );
        } else {
            assert_no_audio(&path);
        }
    }

    directory.assert_no_staging(&[
        "default.mkv",
        "muted.mkv",
        "named.mkv",
        "primary.mkv",
        "secondary.mkv",
        "silent-default.mkv",
        "silent-primary.mkv",
    ]);
}

fn decoded_pcm(path: &Path) -> Vec<i16> {
    let output = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(path)
        .args(["-map", "0:a:0", "-f", "s16le", "pipe:1"])
        .output()
        .unwrap();
    assert_success(&output, "decode mixed audio PCM");
    let (samples, remainder) = output.stdout.as_chunks::<2>();
    assert!(remainder.is_empty());
    samples.iter().copied().map(i16::from_le_bytes).collect()
}

#[test]
fn audio_graph_mix_uses_primary_clock_and_fixed_gains() {
    let directory = FixtureDirectory::new();
    let a = directory.file("a.mkv");
    let b = directory.file("b.mkv");
    fixture(&a, "blue", Some((613, "2.257")));
    fixture(&b, "red", Some((1117, "2.132")));
    let destination = directory.file("mixed.mkv");
    let result = graph_command(&a, &b, &destination)
        .args(["--audio-mix", "base,over"])
        .output()
        .unwrap();
    assert_success(&result, "mix two named video audio sources");
    assert_cfr_video(&destination);
    let a_samples = decoded_pcm(&a);
    let b_samples = decoded_pcm(&b);
    let mixed = decoded_pcm(&destination);
    assert_eq!(mixed.len(), 48_000);
    let sample = |source: &[i16], ordinal: usize, delay: usize| {
        ordinal
            .checked_sub(delay)
            .and_then(|index| source.get(index))
            .copied()
            .unwrap_or(0)
    };
    for (ordinal, actual) in mixed.into_iter().enumerate() {
        let sum = i32::from(sample(&a_samples, ordinal, 257 * 48))
            + i32::from(sample(&b_samples, ordinal, 132 * 48));
        let expected = ((sum + sum.signum()) / 2) as i16;
        assert_eq!(actual, expected, "mixed sample index {ordinal}");
    }
}

#[test]
fn audio_graph_rejects_invalid_explicit_selections_without_touching_destination() {
    let directory = FixtureDirectory::new();
    let primary = directory.file("primary.mkv");
    let secondary = directory.file("secondary-silent.mkv");
    fixture(&primary, "blue", Some((613, "2.257")));
    fixture(&secondary, "red", None);
    let existing_path = directory.file("existing.mkv");
    let original = b"pre-existing destination must remain unchanged";
    fs::write(&existing_path, original).unwrap();

    for label in ["missing-label", "over"] {
        let output = graph_command(&primary, &secondary, &existing_path)
            .args(["--audio-input", label])
            .env("WGPU_BACKEND", "motionforge-invalid-backend")
            .output()
            .expect("run audio selection preflight");
        let message = diagnostic(&output).to_ascii_lowercase();
        assert!(
            !output.status.success(),
            "audio selection {label:?} must fail"
        );
        assert!(
            message.contains(label) && message.contains("audio"),
            "audio selection {label:?} must report the audio source before GPU setup: {message}"
        );
        assert_eq!(fs::read(&existing_path).unwrap(), original);
        directory.assert_no_staging(&["existing.mkv", "primary.mkv", "secondary-silent.mkv"]);
    }
}

#[test]
fn cfr_fanout_copies_default_primary_pcm_into_every_video() {
    let directory = FixtureDirectory::new();
    let primary = directory.file("primary.mkv");
    let lighter = directory.file("lighter.mkv");
    let darker = directory.file("darker.mkv");
    fixture(&primary, "blue", Some((613, "2.257")));

    let mut command = Command::new(env!("CARGO_BIN_EXE_mforge"));
    if cfg!(target_os = "macos") {
        command.env("WGPU_BACKEND", "metal");
    }
    let output = command
        .args([
            "-i",
            &format!("base={}", primary.display()),
            "--filter-complex",
            "[base]exposure=stops=-0.5[dark];[base]exposure=stops=0.5[light]",
            "--map",
            "[light]",
            "--map",
            "[dark]",
            "-o",
        ])
        .arg(&lighter)
        .arg("-o")
        .arg(&darker)
        .output()
        .expect("run a CFR graph with two mapped video destinations");
    if !output.status.success() && std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        let message = diagnostic(&output).to_ascii_lowercase();
        if message.contains("failed to acquire a gpu adapter:")
            || message.contains("no suitable gpu adapters")
            || message.contains("failed to find a suitable adapter")
        {
            eprintln!("SKIP native CFR fan-out: GPU unavailable: {message}");
            return;
        }
    }
    assert_success(&output, "fan out CFR videos with default primary audio");

    let expected_audio = audio_packets(&primary)
        .into_iter()
        .filter(|packet| packet.pts >= 2000 && packet.pts + packet.duration <= 3000)
        .map(|packet| AudioPacket {
            pts: packet.pts - 2000,
            dts: packet.dts - 2000,
            ..packet
        })
        .collect::<Vec<_>>();
    assert_eq!(expected_audio.len(), 74, "trusted source PCM packet count");
    assert_eq!(expected_audio[0].pts, 257, "source-relative audio delay");
    for destination in [&lighter, &darker] {
        assert_cfr_video(destination);
        assert_eq!(
            audio_packets(destination),
            expected_audio,
            "{destination:?}: pinned packet timings and payload hashes"
        );
    }
    let branch_pixels = [&lighter, &darker].map(|destination| {
        let frame = Command::new("ffmpeg")
            .args(["-nostdin", "-v", "error", "-i"])
            .arg(destination)
            .args([
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ])
            .output()
            .expect("decode the first lossy CFR output frame");
        assert_success(&frame, "decode CFR branch pixels");
        assert_eq!(frame.stdout.len(), 16 * 16 * 3);
        frame
            .stdout
            .as_chunks::<3>()
            .0
            .iter()
            .map(|pixel| u32::from(pixel[2]))
            .sum::<u32>()
    });
    assert!(
        branch_pixels[0] > branch_pixels[1],
        "the lighter map must retain greater blue intensity: {branch_pixels:?}"
    );
    directory.assert_no_staging(&["darker.mkv", "lighter.mkv", "primary.mkv"]);
}
