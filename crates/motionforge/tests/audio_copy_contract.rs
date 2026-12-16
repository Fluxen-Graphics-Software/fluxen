#![cfg(feature = "ffmpeg")]

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use motionforge::io::{AudioCopyWindow, FrameRate, copy_video_audio, has_audio_stream};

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
            "motionforge-audio-copy-{}-{nonce}-{id}",
            std::process::id()
        ));
        fs::create_dir(&path).expect("reserve an isolated audio fixture directory");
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

fn run_native(tool: &str, arguments: &[&str], path: &Path) -> Output {
    let output = Command::new(tool)
        .args(arguments)
        .arg(path)
        .output()
        .unwrap_or_else(|error| panic!("{tool} is required for the audio fixture: {error}"));
    assert!(
        output.status.success(),
        "{tool} {arguments:?} {path:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn make_audio_source(path: &Path) {
    run_native(
        "ffmpeg",
        &[
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=blue:s=16x16:r=4:d=1",
            "-f",
            "lavfi",
            "-i",
            "sine=613:r=48000:d=1",
            "-f",
            "lavfi",
            "-i",
            "sine=1117:r=48000:d=1.1",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map",
            "2:a:0",
            "-vf",
            "setpts=PTS+2/TB",
            "-filter:a:0",
            "asetnsamples=n=480:p=1,asetpts=PTS+2.257/TB",
            "-filter:a:1",
            "asetnsamples=n=480:p=1,asetpts=PTS+1.997/TB",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "ffv1",
            "-c:a",
            "pcm_s16le",
        ],
        path,
    );
}

fn make_video_stage(path: &Path, clock_filter: &str) {
    run_native(
        "ffmpeg",
        &[
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=red:s=16x16:r=4:d=1",
            "-vf",
            clock_filter,
            "-fps_mode",
            "passthrough",
            "-c:v",
            "ffv1",
        ],
        path,
    );
}

#[derive(Debug, PartialEq, Eq)]
struct Packet {
    pts: i64,
    dts: i64,
    duration: i64,
    hash: String,
}

fn probe(path: &Path, args: &[&str]) -> String {
    String::from_utf8(run_native("ffprobe", args, path).stdout).expect("ffprobe returns UTF-8")
}

fn packets(path: &Path, selector: &str) -> Vec<Packet> {
    packets_on_clock(path, selector, "1/1000")
}

fn packets_on_clock(path: &Path, selector: &str, time_base: &str) -> Vec<Packet> {
    let output = probe(
        path,
        &[
            "-v",
            "error",
            "-select_streams",
            selector,
            "-show_entries",
            "packet=pts,dts,duration,data_hash:stream=time_base",
            "-show_data_hash",
            "sha256",
            "-of",
            "compact=p=0",
        ],
    );
    let mut lines = output.lines().collect::<Vec<_>>();
    let expected_time_base = format!("time_base={time_base}");
    assert_eq!(
        lines.pop(),
        Some(expected_time_base.as_str()),
        "native fixture stream {selector} in {path:?} should expose the requested ticks"
    );
    lines
        .into_iter()
        .map(|line| {
            let value = |key| {
                line.split('|')
                    .filter_map(|field| field.split_once('='))
                    .find_map(|(name, value)| (name == key).then_some(value))
                    .unwrap_or_else(|| panic!("missing {key} for {selector} in {path:?}: {line}"))
            };
            let ticks = |key| {
                value(key).parse().unwrap_or_else(|error| {
                    panic!("invalid {key} for {selector} in {path:?}: {line}: {error}")
                })
            };
            Packet {
                pts: ticks("pts"),
                dts: ticks("dts"),
                duration: ticks("duration"),
                hash: value("data_hash").to_owned(),
            }
        })
        .collect()
}

#[test]
fn copy_keeps_all_complete_pcm_packets_and_the_encoded_video_on_one_clock() {
    let directory = TestDirectory::new();
    let source = directory.file("source.mkv");
    make_audio_source(&source);
    assert!(has_audio_stream(&source).expect("probe selected audio source"));
    assert_eq!(packets(&source, "v:0")[0].pts, 2000);

    // Exercise both CFR's zero-based output clock and an absolute, nonzero stage origin.
    for (label, clock_filter, output_origin_ms, expected_end) in [
        ("rebased", "setpts=PTS", 0, "1.000000"),
        ("absolute", "setpts=PTS+1", 250, "1.250000"),
    ] {
        let stage = directory.file(&format!("{label}-stage.mkv"));
        let output = directory.file(&format!("{label}-muxed.mkv"));
        make_video_stage(&stage, clock_filter);
        assert!(!has_audio_stream(&stage).expect("probe silent encoded video stage"));
        let stage_packets = packets(&stage, "v:0");
        assert_eq!(stage_packets.len(), 4);
        assert_eq!(stage_packets[0].pts, output_origin_ms);
        assert_ne!(
            stage_packets[0].hash,
            packets(&source, "v:0")[0].hash,
            "the selected source video must differ from the rendered stage video"
        );
        let window = AudioCopyWindow::new(2.0, output_origin_ms as f64 / 1000.0, 1.0)
            .expect("construct a finite one-second copy window");
        copy_video_audio(&stage, &source, &output, window)
            .unwrap_or_else(|error| panic!("{label} packet copy: {error}"));

        assert!(has_audio_stream(&output).expect("probe muxed result"));
        assert_eq!(
            probe(
                &output,
                &[
                    "-v",
                    "error",
                    "-select_streams",
                    "a",
                    "-show_entries",
                    "stream=codec_name,sample_rate,channels",
                    "-of",
                    "compact=p=0",
                ],
            )
            .lines()
            .collect::<Vec<_>>(),
            ["codec_name=pcm_s16le|sample_rate=48000|channels=1"; 2],
            "{label}: preserve both mono PCM codec descriptors"
        );
        assert_eq!(
            packets(&output, "v:0"),
            stage_packets,
            "{label}: copy the staged encoded video, including every packet timestamp and hash"
        );
        for (selector, first_pts, last_pts, count) in [("a:0", 257, 987, 74), ("a:1", 7, 987, 99)] {
            let input_packets = packets(&source, selector);
            assert!(
                input_packets
                    .iter()
                    .any(|packet| packet.pts < 3000 && packet.pts + packet.duration > 3000),
                "fixture must include a packet intersecting only part of the right boundary"
            );
            if selector == "a:1" {
                assert_eq!(input_packets[0].pts, 1997);
                assert_eq!(input_packets[0].duration, 10);
            }
            let expected = input_packets
                .into_iter()
                .filter(|packet| packet.pts >= 2000 && packet.pts + packet.duration <= 3000)
                .map(|packet| Packet {
                    pts: packet.pts - 2000 + output_origin_ms,
                    dts: packet.dts - 2000 + output_origin_ms,
                    ..packet
                })
                .collect::<Vec<_>>();
            assert_eq!(expected.len(), count);
            assert_eq!(expected.first().unwrap().pts, output_origin_ms + first_pts);
            assert_eq!(expected.last().unwrap().pts, output_origin_ms + last_pts);
            assert_eq!(
                packets(&output, selector),
                expected,
                "{label}: {selector} sample payloads and relative presentation intervals"
            );
        }
        assert_eq!(
            probe(
                &output,
                &[
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=nw=1:nk=1"
                ]
            )
            .trim(),
            expected_end,
            "{label}: no audio packet may extend the encoded video end"
        );
    }
}

fn decoded_pcm(path: &Path, directory: &TestDirectory) -> Vec<u8> {
    let raw = directory.file("decoded.s16le");
    run_native(
        "ffmpeg",
        &[
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            path.to_str().unwrap(),
            "-map",
            "0:a:0",
            "-c:a",
            "pcm_s16le",
            "-f",
            "s16le",
        ],
        &raw,
    );
    fs::read(raw).expect("read decoded PCM samples")
}

#[test]
fn cfr_audio_copy_keeps_the_packet_ending_exactly_at_the_video_boundary() {
    let directory = TestDirectory::new();
    let stage = directory.file("cfr-stage.mov");
    run_native(
        "ffmpeg",
        &[
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=red:s=16x16:r=24",
            "-frames:v",
            "2",
            "-video_track_timescale",
            "12288",
            "-c:v",
            "mpeg4",
        ],
        &stage,
    );
    let video = packets_on_clock(&stage, "v:0", "1/12288");
    assert_eq!(
        video
            .iter()
            .map(|packet| (packet.pts, packet.dts, packet.duration))
            .collect::<Vec<_>>(),
        [(0, 0, 512), (512, 512, 512)],
        "staged video must end at exactly 2/24 s"
    );

    for (end_sample, kept_samples) in [(3999, 3999), (4001, 2100), (4000, 4000)] {
        let source = directory.file(&format!("source-{end_sample}.nut"));
        let destination = directory.file(&format!("muxed-{end_sample}.mov"));
        let filter = format!("atrim=end_sample={end_sample},asetnsamples=n=2100:p=0");
        run_native(
            "ffmpeg",
            &[
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "sine=313:r=48000",
                "-af",
                &filter,
                "-c:a",
                "pcm_s16le",
            ],
            &source,
        );
        let audio = packets_on_clock(&source, "a:0", "1/48000");
        assert_eq!(
            audio
                .iter()
                .map(|packet| (packet.pts, packet.dts, packet.duration))
                .collect::<Vec<_>>(),
            [(0, 0, 2100), (2100, 2100, end_sample - 2100)],
            "fixture must vary only the last packet's end on the 48 kHz source clock"
        );
        let window =
            AudioCopyWindow::with_cfr_duration(0.0, 0.0, FrameRate::new(24, 1).unwrap(), 2)
                .expect("construct an exact two-frame CFR window");
        copy_video_audio(&stage, &source, &destination, window).expect("remux native CFR fixture");
        assert_eq!(
            packets_on_clock(&destination, "v:0", "1/12288"),
            video,
            "two video packets must retain their payloads and exact clocks"
        );
        let source_pcm = decoded_pcm(&source, &directory);
        let destination_pcm = decoded_pcm(&destination, &directory);
        assert_eq!(source_pcm.len(), end_sample as usize * 2);
        assert_eq!(
            destination_pcm.len(),
            kept_samples * 2,
            "whole PCM packets when the last ends at sample {end_sample}; video ends at 4000"
        );
        assert_eq!(
            destination_pcm,
            source_pcm[..kept_samples * 2],
            "retained audio sample values for source end {end_sample}"
        );
    }
}

#[test]
fn audio_copy_rejects_an_aliased_destination_and_an_incompatible_container() {
    let directory = TestDirectory::new();
    let stage = directory.file("stage.mkv");
    let source = directory.file("source.mkv");
    make_video_stage(&stage, "setpts=PTS");
    make_audio_source(&source);
    let stage_bytes = fs::read(&stage).unwrap();
    let source_bytes = fs::read(&source).unwrap();

    assert!(
        copy_video_audio(
            &stage,
            &source,
            &stage,
            AudioCopyWindow::new(2.0, 0.0, 1.0).unwrap(),
        )
        .is_err(),
        "in-place muxing would truncate the encoded video stage"
    );
    assert!(
        copy_video_audio(
            &stage,
            &source,
            &directory.file("unsupported.webm"),
            AudioCopyWindow::new(2.0, 0.0, 1.0).unwrap(),
        )
        .is_err(),
        "WebM cannot copy a stream with the FFV1 and PCM codec parameters"
    );
    assert_eq!(fs::read(&stage).unwrap(), stage_bytes);
    assert_eq!(fs::read(&source).unwrap(), source_bytes);
}
