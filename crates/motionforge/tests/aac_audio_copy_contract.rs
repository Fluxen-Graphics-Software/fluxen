#![cfg(feature = "ffmpeg")]

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use motionforge::io::{AudioCopyWindow, copy_video_audio};

struct TestDirectory(PathBuf);

impl TestDirectory {
    fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "motionforge-aac-copy-{}-{nonce}-{id}",
            std::process::id()
        ));
        fs::create_dir(&path).expect("reserve an isolated AAC copy fixture directory");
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

fn run(command: &mut Command) -> Output {
    let result = command
        .output()
        .unwrap_or_else(|error| panic!("start native FFmpeg tool {command:?}: {error}"));
    assert!(
        result.status.success(),
        "{command:?}: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    result
}

fn make_fixtures(video: &Path, audio: &Path) {
    run(Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=red:s=16x16:r=4:d=1",
            "-c:v",
            "libx264",
            "-bf",
            "0",
        ])
        .arg(video));
    run(Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=613:r=48000:d=1",
            "-c:a",
            "aac",
        ])
        .arg(audio));
}

fn probe(path: &Path, options: &[&str]) -> String {
    String::from_utf8(
        run(Command::new("ffprobe")
            .args(["-v", "error"])
            .args(options)
            .arg(path))
        .stdout,
    )
    .expect("ffprobe results should be UTF-8")
}

fn packets(path: &Path, stream: &str) -> String {
    probe(
        path,
        &[
            "-select_streams",
            stream,
            "-show_packets",
            "-show_entries",
            "packet=pts,dts,duration,data_hash:packet_side_data=side_data_type,skip_samples,discard_padding",
            "-show_data_hash",
            "sha256",
            "-of",
            "compact=p=0",
        ],
    )
}

fn decoded_pcm(path: &Path) -> Vec<u8> {
    run(Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(path)
        .args([
            "-map",
            "0:a:0",
            "-f",
            "s16le",
            "-c:a",
            "pcm_s16le",
            "pipe:1",
        ]))
    .stdout
}

#[test]
fn mp4_audio_copy_preserves_the_fully_skipped_aac_priming_packet_and_pcm() {
    let directory = TestDirectory::new();
    let video = directory.file("stage.mp4");
    let audio = directory.file("source.mp4");
    let result = directory.file("copied.mp4");
    make_fixtures(&video, &audio);

    let source_packets = packets(&audio, "a:0");
    let priming = source_packets.lines().next().unwrap();
    for field in [
        "pts=-1024",
        "dts=-1024",
        "duration=1024",
        "side_data_type=Skip Samples",
        "skip_samples=1024",
        "discard_padding=0",
        "data_hash=SHA256:",
    ] {
        assert!(
            priming.contains(field),
            "expected {field} in the verified AAC priming fixture: {priming}"
        );
    }
    assert_eq!(
        source_packets.lines().count(),
        48,
        "one priming packet plus 47 audible packets"
    );

    copy_video_audio(
        &video,
        &audio,
        &result,
        AudioCopyWindow::new(0.0, 0.0, 1.0).unwrap(),
    )
    .expect("copy the fully skipped AAC priming packet into a compatible MP4 edit list");

    assert_eq!(
        packets(&result, "a:0"),
        source_packets,
        "preserve every AAC packet timestamp, duration, hash and priming side datum"
    );
    assert_eq!(
        packets(&result, "v:0"),
        packets(&video, "v:0"),
        "preserve the encoded stage video"
    );
    assert_eq!(
        probe(
            &result,
            &[
                "-select_streams",
                "v:0",
                "-show_entries",
                "frame=pts_time",
                "-of",
                "csv=p=0",
            ],
        )
        .lines()
        .next()
        .and_then(|line| line.split(',').next()),
        Some("0.000000"),
        "the first decoded video frame remains at time zero"
    );
    let extent = probe(
        &result,
        &[
            "-show_entries",
            "format=start_time,duration",
            "-of",
            "compact=p=0",
        ],
    );
    assert_eq!(extent.trim(), "start_time=0.000000|duration=1.000000");

    let pcm = decoded_pcm(&audio);
    assert_eq!(pcm.len(), 48_000 * 2, "one second of 48 kHz mono s16le PCM");
    assert!(
        decoded_pcm(&result) == pcm,
        "remuxed AAC must decode to the exact same 48000 samples"
    );
}

#[test]
fn aac_copy_rejects_a_window_cutting_priming_or_a_non_mp4_destination() {
    let directory = TestDirectory::new();
    let video = directory.file("stage.mp4");
    let audio = directory.file("source.mp4");
    make_fixtures(&video, &audio);

    assert!(
        copy_video_audio(
            &video,
            &audio,
            &directory.file("priming-crosses-window.mp4"),
            AudioCopyWindow::new(-0.010, 0.0, 1.0).unwrap(),
        )
        .is_err(),
        "a priming packet intersecting the source window boundary must remain unsupported"
    );
    assert!(
        copy_video_audio(
            &video,
            &audio,
            &directory.file("unsupported-priming.mkv"),
            AudioCopyWindow::new(0.0, 0.0, 1.0).unwrap(),
        )
        .is_err(),
        "the validated AAC priming mode is limited to MP4"
    );
}
