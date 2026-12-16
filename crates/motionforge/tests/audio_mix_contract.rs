#![cfg(feature = "ffmpeg")]

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use motionforge::{
    CancellationToken,
    io::{AudioCopyWindow, Error, mix_video_audio},
};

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
            "motionforge-audio-mix-{}-{nonce}-{id}",
            std::process::id()
        ));
        fs::create_dir(&path).expect("reserve a native audio mix fixture directory");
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

fn make_pcm_source(path: &Path, signal: &str, clock: &str) {
    run(Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=blue:s=16x16:r=4:d=0.75",
            "-f",
            "lavfi",
            "-i",
            signal,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-vf",
            "setpts=PTS+2/TB",
            "-af",
            clock,
            "-fps_mode",
            "passthrough",
            "-c:v",
            "ffv1",
            "-c:a",
            "pcm_s16le",
        ])
        .arg(path));
}

fn make_video_stage(path: &Path, signal: &str, clock: &str) {
    run(Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            signal,
            "-vf",
            clock,
            "-fps_mode",
            "passthrough",
            "-c:v",
            "ffv1",
        ])
        .arg(path));
}

fn standard_sources(directory: &TestDirectory) -> [PathBuf; 2] {
    let positive = directory.file("positive-with-gap.mkv");
    let negative = directory.file("negative.mkv");
    make_pcm_source(
        &positive,
        "aevalsrc=0.25:s=48000:d=0.2",
        "asetnsamples=n=480:p=1,asetpts='PTS+100800+if(gte(N,4800),4800,0)'",
    );
    make_pcm_source(
        &negative,
        "aevalsrc=-0.125:s=48000:d=0.4",
        "asetnsamples=n=480:p=1,asetpts=PTS+103200",
    );
    [positive, negative]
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

fn video_packets(path: &Path) -> String {
    probe(
        path,
        &[
            "-select_streams",
            "v:0",
            "-show_packets",
            "-show_entries",
            "packet=pts,dts,duration,data_hash",
            "-show_data_hash",
            "sha256",
            "-of",
            "compact=p=0",
        ],
    )
}

fn samples(path: &Path) -> Vec<i16> {
    let raw = run(Command::new("ffmpeg")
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
    .stdout;
    let (values, remainder) = raw.as_chunks::<2>();
    assert!(remainder.is_empty(), "partial sample decoded from {path:?}");
    values
        .iter()
        .map(|pair| i16::from_le_bytes(*pair))
        .collect()
}

#[test]
fn pcm_mix_preserves_timing_silence_fixed_gain_and_encoded_video_packets() {
    let directory = TestDirectory::new();
    let sources = standard_sources(&directory);

    // The primary window origin is 2 s, not either audio source's start. The positive
    // source plays at [2.100,2.200) and [2.300,2.400). The negative source plays at
    // [2.150,2.550). With two sources, our expected values are their exact half gains.
    let common_runs = [
        (0, 4800),
        (4096, 2400),
        (2048, 2400),
        (-2048, 4800),
        (2048, 4800),
    ];
    for (name, video, clock, origin, duration, tail, end) in [
        (
            "clip",
            "color=red:s=16x16:r=4:d=0.5",
            "setpts=PTS",
            0.0,
            0.5,
            [(-2048, 4800), (0, 0)],
            "0.500000",
        ),
        (
            "pad",
            "color=red:s=16x16:r=4:d=0.75",
            "setpts=PTS+1",
            0.25,
            0.75,
            [(-2048, 7200), (0, 9600)],
            "1.000000",
        ),
    ] {
        let encoded = directory.file(&format!("{name}-stage.mkv"));
        let mixed = directory.file(&format!("{name}-mix.mkv"));
        make_video_stage(&encoded, video, clock);
        let window = AudioCopyWindow::new(2.0, origin, duration).unwrap();

        mix_video_audio(&encoded, &sources, &mixed, window, None)
            .unwrap_or_else(|error| panic!("{name}: render the timed PCM mix: {error}"));

        assert_eq!(
            video_packets(&mixed),
            video_packets(&encoded),
            "{name}: muxed video must preserve every encoded packet interval and SHA-256 hash"
        );
        assert_eq!(
            probe(
                &mixed,
                &[
                    "-select_streams",
                    "a",
                    "-show_entries",
                    "stream=codec_name,sample_rate,channels,start_time",
                    "-of",
                    "compact=p=0",
                ],
            )
            .trim(),
            format!("codec_name=pcm_s16le|sample_rate=48000|channels=1|start_time={origin:.6}"),
            "{name}: preserve the declared mono PCM clock and output origin"
        );
        assert_eq!(
            probe(
                &mixed,
                &[
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=nw=1:nk=1"
                ]
            )
            .trim(),
            end,
            "{name}: mixed audio must not extend the video endpoint"
        );
        let expected = common_runs
            .into_iter()
            .chain(tail)
            .flat_map(|(value, count)| std::iter::repeat_n(value, count));
        let actual = samples(&mixed);
        assert_eq!(actual.len(), (duration * 48000.0) as usize);
        for (sample, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
            assert_eq!(
                actual, expected,
                "{name}: sample {sample} on the output clock"
            );
        }
    }
}

#[test]
fn pcm_mix_rounds_signed_half_samples_away_from_zero() {
    let directory = TestDirectory::new();
    let signal = directory.file("signed-unit-samples.mkv");
    let silent = directory.file("silent.mkv");
    let stage = directory.file("stage.mkv");
    let mixed = directory.file("mixed.mkv");
    make_pcm_source(
        &signal,
        "aevalsrc='if(lt(n,6000),1/32768,-1/32768)':s=48000:d=0.25",
        "asetnsamples=n=480:p=1,asetpts=PTS+96000",
    );
    make_pcm_source(
        &silent,
        "aevalsrc=0:s=48000:d=0.25",
        "asetnsamples=n=480:p=1,asetpts=PTS+96000",
    );
    let actual = samples(&signal);
    assert_eq!(actual.len(), 12000);
    assert!(actual[..6000].iter().all(|sample| *sample == 1));
    assert!(actual[6000..].iter().all(|sample| *sample == -1));
    make_video_stage(&stage, "color=red:s=16x16:r=4:d=0.25", "setpts=PTS");
    mix_video_audio(
        &stage,
        &[signal, silent],
        &mixed,
        AudioCopyWindow::new(2.0, 0.0, 0.25).unwrap(),
        None,
    )
    .expect("mix signed half-samples without dropping the silent input");
    let decoded = samples(&mixed);
    assert_eq!(decoded.len(), 12000);
    for (chunk, value) in decoded.as_chunks::<6000>().0.iter().zip([1, -1]) {
        assert!(
            chunk.iter().all(|sample| *sample == value),
            "half-sample segment should round to {value}"
        );
    }
}

#[test]
fn pcm_mix_rejects_mismatched_rates_duplicates_container_and_cancelled_render() {
    let directory = TestDirectory::new();
    let sources = standard_sources(&directory);
    let mismatched = directory.file("rate-44100.mkv");
    make_pcm_source(
        &mismatched,
        "aevalsrc=0.25:s=44100:d=0.2",
        "asetnsamples=n=441:p=1,asetpts=PTS+88200",
    );
    let stage = directory.file("stage.mkv");
    make_video_stage(&stage, "color=red:s=16x16:r=4:d=0.5", "setpts=PTS");
    let baseline = fs::read(&stage).unwrap();
    let window = || AudioCopyWindow::new(2.0, 0.0, 0.5).unwrap();

    for (name, selected) in [
        ("mismatch.mkv", [sources[0].clone(), mismatched]),
        ("duplicate.mkv", [sources[0].clone(), sources[0].clone()]),
        ("unsupported.mp4", sources.clone()),
    ] {
        assert!(
            mix_video_audio(&stage, &selected, &directory.file(name), window(), None).is_err(),
            "mixing must reject {name}"
        );
    }

    let token = CancellationToken::new();
    token.cancel();
    let cancelled = directory.file("cancelled.mkv");
    assert!(matches!(
        mix_video_audio(&stage, &sources, &cancelled, window(), Some(&token)),
        Err(Error::Cancelled)
    ));
    assert!(
        !cancelled.exists(),
        "pre-cancelled mix must not write an output"
    );
    assert_eq!(
        fs::read(&stage).unwrap(),
        baseline,
        "mix failures must preserve the encoded stage"
    );
}

#[test]
fn pcm_mix_preserves_one_visible_matroska_tick_of_silence_between_packets() {
    let directory = TestDirectory::new();
    let signal = directory.file("one-tick-gap.mkv");
    let silent = directory.file("silent.mkv");
    let stage = directory.file("stage.mkv");
    let mixed = directory.file("mixed.mkv");
    make_pcm_source(
        &signal,
        "aevalsrc='if(lt(n,480),0.25,if(lt(n,960),0.5,-0.25))':s=48000:d=0.03",
        "asetnsamples=n=480:p=1,asetpts='PTS+if(gte(N,480),48,0)'",
    );
    make_pcm_source(
        &silent,
        "aevalsrc=0:s=48000:d=0.25",
        "asetnsamples=n=480:p=1,asetpts=PTS",
    );
    let positions = probe(
        &signal,
        &[
            "-select_streams",
            "a:0",
            "-show_entries",
            "packet=pts,duration,size:stream=time_base",
            "-of",
            "compact=p=0",
        ],
    );
    assert_eq!(
        positions.lines().collect::<Vec<_>>(),
        [
            "pts=0|duration=10|size=960",
            "pts=11|duration=10|size=960",
            "pts=21|duration=10|size=960",
            "time_base=1/1000",
        ],
        "a 480-sample packet ends at 10 ms, one full observed Matroska tick before the next packet"
    );
    make_video_stage(&stage, "color=red:s=16x16:r=4:d=0.25", "setpts=PTS");
    mix_video_audio(
        &stage,
        &[signal, silent],
        &mixed,
        AudioCopyWindow::new(0.0, 0.0, 0.25).unwrap(),
        None,
    )
    .expect("mix a gap represented by one native Matroska clock tick");
    assert_eq!(video_packets(&mixed), video_packets(&stage));
    let actual = samples(&mixed);
    assert_eq!(actual.len(), 12000);
    let expected = [(4096, 480), (0, 48), (8192, 480), (-4096, 480), (0, 10512)]
        .into_iter()
        .flat_map(|(value, count)| std::iter::repeat_n(value, count));
    for (sample, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
        assert_eq!(
            actual, expected,
            "sample {sample} after preserving a 1 ms gap"
        );
    }
}

#[test]
fn pcm_mix_recovers_sample_exact_origin_after_nanosecond_rounding() {
    let directory = TestDirectory::new();
    let signal = directory.file("sample-2000-boundary.mkv");
    let silent = directory.file("silent.mkv");
    let stage = directory.file("stage.mkv");
    let mixed = directory.file("mixed.mkv");
    make_pcm_source(
        &signal,
        "aevalsrc='if(lt(n,2000),0.25,-0.125)':s=48000:d=0.06",
        "asetnsamples=n=480:p=1,asetpts=PTS",
    );
    make_pcm_source(
        &silent,
        "aevalsrc=0:s=48000:d=0.25",
        "asetnsamples=n=480:p=1,asetpts=PTS",
    );
    make_video_stage(&stage, "color=red:s=16x16:r=4:d=0.25", "setpts=PTS");
    mix_video_audio(
        &stage,
        &[signal, silent],
        &mixed,
        AudioCopyWindow::new(1.0 / 24.0, 0.0, 0.25).unwrap(),
        None,
    )
    .expect("1/24 second is exactly sample 2000 at 48 kHz despite nanosecond representation");
    assert_eq!(video_packets(&mixed), video_packets(&stage));
    let actual = samples(&mixed);
    assert_eq!(actual.len(), 12000);
    for (sample, value) in actual.into_iter().enumerate() {
        let expected = if sample < 880 { -2048 } else { 0 };
        assert_eq!(
            value, expected,
            "sample {sample} with exact sample-clock origin"
        );
    }
}
