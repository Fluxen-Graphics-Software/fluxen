#![cfg(feature = "ffmpeg")]

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

use motionforge::io::{FrameEnvelope, FrameSequence, FrameStream, Input, PixelFormat};

const FRAME_COUNT: usize = 192;
const FIRST_PTS_SECONDS: f64 = 2.0;
const VISITED_ORDINAL: usize = 139;

struct TestDirectory(PathBuf);

impl TestDirectory {
    fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "motionforge-ordinal-seek-{}-{id}",
            std::process::id()
        ));
        fs::create_dir(&path).expect("reserve native indexed seek fixture directory");
        Self(path)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn require_success(output: Output, operation: &str) -> Output {
    assert!(
        output.status.success(),
        "{operation}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn fixture(path: &Path, vfr: bool, interframe: bool) {
    let timing = if vfr {
        "setpts=PTS+2/TB+floor(N/5)"
    } else {
        "setpts=PTS+2/TB"
    };
    let source = format!("testsrc2=s=80x48:r=8:d={}", FRAME_COUNT / 8);
    let mut command = Command::new("ffmpeg");
    command.args([
        "-nostdin",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        &source,
        "-vf",
        timing,
        "-fps_mode",
        "passthrough",
        "-g",
        "8",
    ]);
    if interframe {
        command.args([
            "-c:v",
            "libx264",
            "-bf",
            "2",
            "-x264-params",
            "b-adapt=0:scenecut=0",
            "-pix_fmt",
            "yuv420p",
        ]);
    } else {
        command.args(["-c:v", "ffv1"]);
    }
    require_success(
        command
            .arg(path)
            .output()
            .expect("FFmpeg is required for the seek fixture"),
        "generate indexed video fixture",
    );
}

fn open(path: &Path) -> FrameSequence {
    FrameSequence::open_with_format(Input::video(path), PixelFormat::Rgba8, None)
        .expect("open the native seek fixture")
}

fn decoded_truth(path: &Path) -> Vec<FrameEnvelope> {
    let mut stream = open(path);
    let mut frames = Vec::new();
    while let Some(frame) = stream.next_envelope().expect("sequential reference decode") {
        assert_eq!(frame.index, frames.len() as u64);
        frames.push(frame);
    }
    assert_eq!(frames.len(), FRAME_COUNT, "native fixture frame count");
    assert_eq!(frames[0].pts_seconds, FIRST_PTS_SECONDS);
    frames
}

fn assert_same_envelope(actual: &FrameEnvelope, expected: &FrameEnvelope, step: &str) {
    assert_eq!(actual.index, expected.index, "{step}: decoded ordinal");
    assert_eq!(
        actual.pts_seconds.to_bits(),
        expected.pts_seconds.to_bits(),
        "{step}: exact presentation timestamp"
    );
    assert_eq!(
        actual.descriptor().unwrap(),
        expected.descriptor().unwrap(),
        "{step}: image metadata"
    );
    let actual = &actual.packed().unwrap().pixels;
    let expected = &expected.packed().unwrap().pixels;
    assert_eq!(actual.len(), expected.len(), "{step}: packed size");
    if let Some(index) = actual
        .iter()
        .zip(expected)
        .position(|(left, right)| left != right)
    {
        panic!(
            "{step}: packed byte {index} differs, seek={} sequential={}",
            actual[index], expected[index]
        );
    }
}

#[test]
fn observed_ffv1_seek_replays_a_short_suffix_at_the_exact_cfr_or_vfr_ordinal() {
    let directory = TestDirectory::new();
    for (label, vfr) in [("cfr", false), ("vfr", true)] {
        let path = directory.file(&format!("{label}.mkv"));
        fixture(&path, vfr, false);
        let truth = decoded_truth(&path);
        let nominal = FIRST_PTS_SECONDS + VISITED_ORDINAL as f64 / 8.0;
        let expected_pts = nominal
            + if vfr {
                (VISITED_ORDINAL / 5) as f64 / 8.0
            } else {
                0.0
            };
        assert_eq!(
            truth[VISITED_ORDINAL].pts_seconds, expected_pts,
            "{label}: independently known fixture PTS"
        );
        assert_ne!(
            truth[VISITED_ORDINAL].packed().unwrap().pixels,
            truth[VISITED_ORDINAL + 1].packed().unwrap().pixels,
            "{label}: adjacent tested ordinals must have distinguishable payloads"
        );

        let mut observed = open(&path);
        assert!(
            observed.enable_video_ordinal_index(),
            "{label}: local seekable FFV1 supports indexing"
        );
        for expected in &truth {
            let actual = observed
                .next_envelope()
                .expect("observe indexed fixture")
                .expect("one indexed envelope per reference sample");
            assert_same_envelope(&actual, expected, label);
        }
        assert!(
            observed
                .next_envelope()
                .expect("drain the indexed source")
                .is_none()
        );

        for target in [VISITED_ORDINAL, 136] {
            let (actual, replayed) = observed
                .try_seek_observed_frame(target as u64)
                .expect("seek a visited FFV1 frame")
                .expect("a valid visited keyframe anchor must be usable");
            assert_same_envelope(&actual, &truth[target], label);
            assert!(
                replayed > 0 && replayed < target as u64 + 1,
                "{label}: seeking to ordinal {target} replayed {replayed} envelopes; sequential restart would require {}",
                target + 1,
            );
            let next = observed
                .next_envelope()
                .expect("resume decoding after seek")
                .expect("next presentation sample after seek");
            assert_same_envelope(&next, &truth[target + 1], label);
        }
    }
}

#[test]
fn observed_video_seek_without_an_anchor_returns_a_sequential_fallback() {
    let directory = TestDirectory::new();
    let path = directory.file("cold.mkv");
    fixture(&path, false, false);
    let mut cold = open(&path);
    assert!(cold.enable_video_ordinal_index());
    assert!(
        cold.try_seek_observed_frame(VISITED_ORDINAL as u64)
            .expect("a cold index is a normal unavailable seek")
            .is_none(),
        "the decoder cannot infer an unobserved frame ordinal from the nominal frame rate"
    );
    let truth = decoded_truth(&path);
    let mut reopened = open(&path);
    for expected in &truth[..=VISITED_ORDINAL] {
        let actual = reopened.next_envelope().unwrap().unwrap();
        assert_same_envelope(&actual, expected, "cold seek fallback");
    }
}

#[test]
fn observed_video_seek_falls_back_for_h264_with_reordered_b_frames() {
    let directory = TestDirectory::new();
    let path = directory.file("b-frames.mkv");
    fixture(&path, true, true);
    let pictures = require_success(
        Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "frame=pict_type",
                "-of",
                "default=nw=1:nk=1",
            ])
            .arg(&path)
            .output()
            .expect("ffprobe is required to qualify the B-frame fixture"),
        "verify native B-frame reordering input",
    );
    assert!(
        String::from_utf8_lossy(&pictures.stdout)
            .lines()
            .any(|line| line.trim() == "B"),
        "the unsupported codec fixture must contain actual B frames"
    );
    let truth = decoded_truth(&path);
    let mut stream = open(&path);
    assert!(
        !stream.enable_video_ordinal_index(),
        "H.264 is outside the first verified index scope"
    );
    for expected in &truth[..=VISITED_ORDINAL] {
        let actual = stream.next_envelope().unwrap().unwrap();
        assert_same_envelope(&actual, expected, "H.264 sequential route");
    }
    assert!(
        stream
            .try_seek_observed_frame(136)
            .expect("unsupported index requests are a normal fallback")
            .is_none()
    );
    let mut reopened = open(&path);
    for expected in &truth[..=136] {
        assert_same_envelope(
            &reopened.next_envelope().unwrap().unwrap(),
            expected,
            "H.264 seek fallback",
        );
    }
}
