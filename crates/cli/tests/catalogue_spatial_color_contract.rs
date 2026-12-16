#![cfg(feature = "media")]

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

use motionforge::{
    algorithms::{TranslationWarp, warp_rgba8_translation},
    color::{Sharpen, Vibrance, WhiteBalance, vibrance_rgba8, white_balance_rgba8},
    io::{FrameSequence, FrameStream, Input, PixelFormat},
};
use serde_json::Value;

const WIDTH: u32 = 17;
const HEIGHT: u32 = 13;
const DX: i32 = -2;
const DY: i32 = 3;
const FFMPEG_GRAPH: &str = "[base]white-balance=temperature=8100:tint=-0.28[balanced];[balanced]vibrance=amount=0.65[vivid];[vivid]sharpen=amount=0.65[sharp];[sharp]warp=dx=-2:dy=3[out]";
const COMPACT_GRAPH: &str = "[base]white-balance=temperature:8100,tint:-0.28[balanced];[balanced]vibrance=amount:0.65[vivid];[vivid]sharpen=amount:0.65[sharp];[sharp]warp=dx:-2,dy:3[out]";

struct FixtureDirectory(PathBuf);

impl FixtureDirectory {
    fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "mforge-catalogue-spatial-color-{}-{id}",
            std::process::id()
        ));
        fs::create_dir(&directory).expect("reserve an isolated catalogue fixture directory");
        Self(directory)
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

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_mforge"))
}

fn diagnostic(output: &Output) -> String {
    format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn without_gpu(arguments: &[&str]) -> Output {
    cli()
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .args(arguments)
        .output()
        .expect("start CLI parser or catalogue contract")
}

fn require_success(output: &Output, action: &str) {
    assert!(output.status.success(), "{action}: {}", diagnostic(output));
}

#[test]
fn catalogue_reports_spatial_color_defaults_and_real_warp_border() {
    for (name, defaults) in [
        (
            "white-balance",
            &[("temperature", "6500"), ("tint", "0")][..],
        ),
        ("vibrance", &[("amount", "0")][..]),
        ("sharpen", &[("amount", "0")][..]),
        ("warp", &[("dx", "0"), ("dy", "0")][..]),
    ] {
        let output = without_gpu(&["filters", name, "--format", "json"]);
        require_success(&output, name);
        let records: Vec<Value> = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(records.len(), 1, "{name}: one catalogue entry");
        let record = &records[0];
        assert_eq!(record["name"], name);
        assert!(record["inputs"][0].as_str().unwrap().contains("RGBA8"));
        assert!(record["outputs"][0].as_str().unwrap().contains("RGBA8"));
        assert!(record["backend"].as_str().unwrap().contains("wgpu"));
        assert!(
            record["example"].as_str().unwrap().contains(name),
            "{name}: catalogue example should invoke this operation"
        );
        let parameters = record["parameters"].as_array().unwrap();
        assert_eq!(parameters.len(), defaults.len(), "{name}: parameter count");
        for &(key, default) in defaults {
            let parameter = parameters
                .iter()
                .find(|parameter| parameter["name"] == key)
                .unwrap_or_else(|| panic!("{name}: missing parameter {key}"));
            assert_eq!(parameter["default"], default, "{name}: {key} default");
        }
        if name == "warp" {
            assert!(
                record
                    .to_string()
                    .to_ascii_lowercase()
                    .contains("transparent"),
                "the catalogue needs to describe integer warp's transparent border"
            );
        }
    }
}

#[test]
fn catalogue_spatial_color_graph_serializes_both_dialects_and_identity_defaults() {
    let emit = |syntax, expression| {
        let output = without_gpu(&[
            "-i",
            "base=still:deliberately-missing.png",
            "--filter-syntax",
            syntax,
            "--filter-complex",
            expression,
            "-map",
            "[out]",
            "--print-graph",
        ]);
        require_success(&output, syntax);
        assert!(output.stderr.is_empty(), "{}", diagnostic(&output));
        String::from_utf8(output.stdout).expect("canonical graph text")
    };
    let canonical = format!("{FFMPEG_GRAPH}\nMapped outputs: [out]\n");
    assert_eq!(emit("ffmpeg", FFMPEG_GRAPH), canonical);
    assert_eq!(emit("compact", COMPACT_GRAPH), canonical);
    assert_eq!(emit("ffmpeg", canonical.lines().next().unwrap()), canonical);
    assert_eq!(
        emit(
            "ffmpeg",
            "[base]white-balance[balanced];[balanced]vibrance[vivid];[vivid]sharpen[sharp];[sharp]warp[out]"
        ),
        "[base]white-balance=temperature=6500:tint=0[balanced];[balanced]vibrance=amount=0[vivid];[vivid]sharpen=amount=0[sharp];[sharp]warp=dx=0:dy=0[out]\nMapped outputs: [out]\n"
    );
}

#[test]
fn catalogue_spatial_color_bounds_are_rejected_before_output_is_staged() {
    let directory = FixtureDirectory::new();
    let destination = directory.file("unpublished.png");
    for (operation, hint) in [
        ("white-balance=temperature=1999", "white-balance"),
        ("white-balance=tint=-1.01", "white-balance"),
        ("vibrance=amount=1.001", "vibrance"),
        ("vibrance=amount=NaN", "vibrance"),
        ("sharpen=amount=-0.01", "sharpen"),
        ("sharpen=amount=4.01", "sharpen"),
        ("warp=dx=1.5", "dx"),
        ("warp=dy=-2147483649", "dy"),
    ] {
        let expression = format!("[base]{operation}[out]");
        let output = without_gpu(&[
            "-i",
            "base=still:deliberately-missing.png",
            "--filter-complex",
            &expression,
            "-map",
            "[out]",
            "-o",
            destination.to_str().unwrap(),
        ]);
        let message = diagnostic(&output).to_ascii_lowercase();
        assert!(!output.status.success(), "{operation} should fail");
        assert!(
            message.contains(hint) && message.contains("line 1, column"),
            "{operation}: diagnostic should name the invalid setting and source location: {message}"
        );
        assert!(
            !message.contains("unknown filter"),
            "{operation}: the CLI should recognize the operation: {message}"
        );
        assert!(
            fs::read_dir(&directory.0).unwrap().next().is_none(),
            "{operation} should leave the destination directory empty"
        );
    }
}

fn render(input: &Path, output: &Path) -> Output {
    let mut command = cli();
    if cfg!(target_os = "macos") {
        command.env("WGPU_BACKEND", "metal");
    }
    command
        .args([
            "-i",
            &format!("base=still:{}", input.display()),
            "--filter-complex",
            FFMPEG_GRAPH,
            "-map",
            "[out]",
            "-o",
        ])
        .arg(output)
        .output()
        .expect("start composed CLI graph")
}

fn sharpen_with_replicated_edges(pixels: &[u8]) -> Vec<u8> {
    // The CPU Sharpen omits unavailable neighbors at its own boundary. Pad by one texel
    // on every side so the oracle's interior uses the graph shader's replicated edges.
    let padded_width = WIDTH + 2;
    let padded_height = HEIGHT + 2;
    let mut padded = Vec::with_capacity((padded_width * padded_height * 4) as usize);
    for y in 0..padded_height {
        for x in 0..padded_width {
            let source_x = x.saturating_sub(1).min(WIDTH - 1);
            let source_y = y.saturating_sub(1).min(HEIGHT - 1);
            let index = ((source_y * WIDTH + source_x) * 4) as usize;
            padded.extend_from_slice(&pixels[index..index + 4]);
        }
    }
    let sharpened = Sharpen::new(0.65)
        .unwrap()
        .apply_rgba8(&padded, padded_width, padded_height)
        .unwrap();
    sharpened
        .chunks_exact((padded_width * 4) as usize)
        .skip(1)
        .take(HEIGHT as usize)
        .flat_map(|row| row[4..(WIDTH * 4 + 4) as usize].iter().copied())
        .collect()
}

#[test]
fn catalogue_spatial_color_chain_matches_cpu_and_translates_alpha_exactly() {
    let directory = FixtureDirectory::new();
    let plate = directory.file("plate.png");
    let destination = directory.file("processed.png");
    let pixels = (0..WIDTH * HEIGHT)
        .flat_map(|index| {
            [
                (13 * index + 17) as u8,
                (41 * index + 63) as u8,
                (29 * index + 117) as u8,
                (1 + (47 * index) % 255) as u8,
            ]
        })
        .collect::<Vec<_>>();
    image::save_buffer(&plate, &pixels, WIDTH, HEIGHT, image::ColorType::Rgba8)
        .expect("write an odd-sized PNG with varying alpha");
    let output = render(&plate, &destination);
    if !output.status.success() && std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        let message = diagnostic(&output).to_ascii_lowercase();
        if message.contains("failed to acquire a gpu adapter:")
            || message.contains("no suitable gpu adapters")
        {
            eprintln!("SKIP native spatial color catalogue graph: {message}");
            return;
        }
    }
    require_success(&output, "render the composed spatial color graph");

    let balanced = white_balance_rgba8(
        &pixels,
        WIDTH,
        HEIGHT,
        WhiteBalance::new(8100.0, -0.28).unwrap(),
    )
    .unwrap();
    let vivid = vibrance_rgba8(&balanced, WIDTH, HEIGHT, Vibrance::new(0.65).unwrap()).unwrap();
    let sharp = sharpen_with_replicated_edges(&vivid);
    let expected =
        warp_rgba8_translation(&sharp, WIDTH, HEIGHT, TranslationWarp::new(DX, DY)).unwrap();
    assert_ne!(balanced, pixels, "fixture exercises white balance");
    assert_ne!(vivid, balanced, "fixture exercises vibrance");
    assert_ne!(sharp, vivid, "fixture exercises sharpening");
    let mut decoder =
        FrameSequence::open_with_format(Input::video(&destination), PixelFormat::Rgba8, None)
            .expect("decode published PNG");
    let frame = decoder.next_envelope().unwrap().expect("one PNG frame");
    let image = frame.packed().unwrap();
    assert_eq!((image.width, image.height), (WIDTH, HEIGHT));
    assert_eq!(frame.index, 0);
    assert_eq!(frame.pts_seconds, 0.0);
    assert!(decoder.next_envelope().unwrap().is_none());
    assert_eq!(image.pixels.len(), expected.len());

    let mut transparent = 0;
    for (index, (observed, predicted)) in image
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(expected.as_chunks::<4>().0)
        .enumerate()
    {
        if predicted[3] == 0 {
            assert_eq!(observed, &[0; 4], "transparent border at pixel {index}");
            transparent += 1;
            continue;
        }
        assert_eq!(observed[3], predicted[3], "shifted alpha at pixel {index}");
        for channel in 0..3 {
            assert!(
                observed[channel].abs_diff(predicted[channel]) <= 3,
                "RGB at pixel {index}, channel {channel}: GPU {}, CPU {}",
                observed[channel],
                predicted[channel]
            );
        }
    }
    assert_eq!(transparent, (WIDTH * HEIGHT - 15 * 10) as usize);
}
