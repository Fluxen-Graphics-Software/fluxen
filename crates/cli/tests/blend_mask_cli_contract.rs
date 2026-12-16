#![cfg(feature = "media")]

use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use image::{Rgba, RgbaImage};

const WIDTH: u32 = 17;
const HEIGHT: u32 = 13;
const IMPLICIT_BLEND: &str = "[base][foreground][matte]blend=mode=normal[out]";
const EXPLICIT_CONTAIN: &str = "[base][foreground][matte]blend=mode=normal:mask-fit=contain[out]";
const EXPLICIT_NATIVE: &str = "[base][foreground][matte]blend=mode=normal:mask-fit=native[out]";
const VERSION_ONE: &str = r#"# mforge-document: {"schema_version":1,"inputs":["base","foreground","matte"],"nodes":[{"id":"blend-node","output":"out"}],"outputs":["out"]}"#;

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("mforge-mask-{}-{nonce}-{id}", std::process::id()));
        fs::create_dir(&root).expect("create isolated mask fixture");
        let fixture = Self(root);
        for (file, value) in [("base.png", 0), ("foreground.png", 255)] {
            RgbaImage::from_pixel(WIDTH, HEIGHT, Rgba([value, value, value, 255]))
                .save(fixture.0.join(file))
                .unwrap();
        }
        RgbaImage::from_fn(2, 1, |x, _| {
            Rgba([if x == 0 { 0 } else { 255 }, 17, 237, 255])
        })
        .save(fixture.0.join("matte.png"))
        .unwrap();
        fixture
    }

    fn cli(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_mforge"));
        command.current_dir(&self.0);
        command
    }

    fn graph(&self, graph_option: &str, source: &str, with_matte: bool) -> Command {
        let mut command = self.cli();
        command.args([
            "-i",
            "base=still:base.png",
            "-i",
            "foreground=still:foreground.png",
        ]);
        if with_matte {
            command.args(["-i", "matte=still:matte.png"]);
        }
        command.args([graph_option, source, "-map", "[out]"]);
        command
    }

    fn quick(&self, with_matte: bool) -> Command {
        let mut command = self.cli();
        command.args([
            "blend",
            "--base",
            "base.png",
            "--foreground",
            "foreground.png",
        ]);
        if with_matte {
            command.args(["--mask", "matte.png"]);
        }
        command
    }

    fn print(&self, mut command: Command) -> String {
        let output = command
            .arg("--print-graph")
            .output()
            .expect("mforge should run");
        assert!(
            output.status.success(),
            "canonical graph: {}",
            diagnostics(&output)
        );
        String::from_utf8(output.stdout).expect("canonical graph should be UTF-8")
    }

    fn render(&self, mut command: Command, path: &str) -> RgbaImage {
        command
            .args(["-o", path])
            .env("MOTIONFORGE_REQUIRE_GPU", "1");
        if cfg!(target_os = "macos") {
            command.env("WGPU_BACKEND", "metal");
        }
        let output = command.output().expect("mforge should run");
        assert!(
            output.status.success(),
            "render {path}: {}",
            diagnostics(&output)
        );
        image::open(self.0.join(path))
            .expect("decode published PNG")
            .into_rgba8()
    }

    fn assert_only_inputs_remain(&self) {
        let mut files = fs::read_dir(&self.0)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect::<Vec<_>>();
        files.sort_unstable();
        assert_eq!(files, ["base.png", "foreground.png", "matte.png"]);
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn diagnostics(output: &Output) -> String {
    format!(
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn assert_opaque_matte(image: &RgbaImage, label: &str, covered: impl Fn(u32, u32) -> bool) {
    assert_eq!(image.dimensions(), (WIDTH, HEIGHT), "{label}");
    for (x, y, pixel) in image.enumerate_pixels() {
        let value = if covered(x, y) { 255 } else { 0 };
        assert_eq!(
            pixel.0,
            [value, value, value, 255],
            "{label} pixel ({x},{y})"
        );
    }
}

#[test]
fn new_masked_graphs_default_to_centered_contain_with_canonical_explicit_fit() {
    let fixture = Fixture::new();
    let make_graph = |source| fixture.graph("--filter-complex", source, true);
    let implicit_text = fixture.print(make_graph(IMPLICIT_BLEND));
    let explicit_text = fixture.print(make_graph(EXPLICIT_CONTAIN));
    assert_eq!(implicit_text, explicit_text);
    assert!(
        implicit_text.contains(":mask-fit=contain"),
        "{implicit_text}"
    );

    let implicit = fixture.render(make_graph(IMPLICIT_BLEND), "implicit.png");
    let explicit = fixture.render(make_graph(EXPLICIT_CONTAIN), "explicit.png");
    assert_eq!(
        implicit, explicit,
        "omitting fit must have exact Contain output"
    );
    // The 2:1 matte fits 17 x 8.5 pixels and is vertically centered at y=2.25.
    assert_opaque_matte(&implicit, "centered Contain", |_, y| (2..=10).contains(&y));
}

#[test]
fn older_graph_documents_keep_native_and_canonicalize_it_explicitly() {
    let fixture = Fixture::new();
    let native = fixture.render(
        fixture.graph("--filter-complex", EXPLICIT_NATIVE, true),
        "explicit-native.png",
    );
    // The centered unscaled 2x1 mask starts at edge coordinates (7.5, 6).
    assert_opaque_matte(&native, "explicit Native", |x, y| {
        (7..=8).contains(&x) && y == 6
    });
    for (document, content) in [
        (
            "version-one.mfg",
            format!("{VERSION_ONE}\n{IMPLICIT_BLEND}\n"),
        ),
        ("legacy.mfg", format!("{IMPLICIT_BLEND}\n")),
    ] {
        fs::write(fixture.0.join(document), content).expect("create legacy graph document");
        let print = fixture.print(fixture.graph("--filter-complex-file", document, true));
        let body = print.lines().next().expect("canonical filtergraph body");
        assert!(body.contains(":mask-fit=native"), "{document}: {print}");
        assert_eq!(
            fixture.print(fixture.graph("--filter-complex", body, true)),
            print
        );

        let image = fixture.render(
            fixture.graph("--filter-complex-file", document, true),
            &format!("{document}.png"),
        );
        assert_eq!(
            image, native,
            "{document} omitted fit must retain historical pixels"
        );
    }
}

#[test]
fn gray_mask_reads_red_coverage_and_matches_quick_blend() {
    let fixture = Fixture::new();
    let graph = "[base][foreground][matte]blend=mode=normal:mask-channel=gray[out]";
    let gray = fixture.render(fixture.graph("--filter-complex", graph, true), "gray.png");
    let mut quick = fixture.quick(true);
    quick.args(["--mask-channel", "gray"]);
    let quick = fixture.render(quick, "quick-gray.png");
    assert_eq!(
        gray, quick,
        "quick Blend and inline graph must render the same gray matte"
    );
    assert_eq!(gray.dimensions(), (WIDTH, HEIGHT));
    for (x, y, pixel) in gray.enumerate_pixels() {
        let coverage = if (2..=10).contains(&y) {
            // The two source samples lie at the quarter and three-quarter points of the fit.
            ((f64::from(x) + 0.5) / 8.5 - 0.5).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let expected = (255.0 * coverage).round() as u8;
        assert_eq!(
            pixel.0[3], 255,
            "gray coverage must not change output alpha at ({x},{y})"
        );
        for value in &pixel.0[..3] {
            assert!(
                value.abs_diff(expected) <= 1,
                "gray coverage at ({x},{y}) expected {expected}, got {pixel:?}",
            );
        }
    }
}

#[test]
fn invalid_or_unbound_mask_channel_does_not_publish_artifacts() {
    let fixture = Fixture::new();
    for (graph, has_matte, expected) in [
        (
            "[base][foreground][matte]blend=mode=normal:mask-channel=luma[out]",
            true,
            "mask-channel",
        ),
        (
            "[base][foreground]blend=mode=normal:mask-channel=gray[out]",
            false,
            "matte",
        ),
    ] {
        let output = fixture
            .graph("--filter-complex", graph, has_matte)
            .args(["-o", "invalid.png"])
            .output()
            .expect("mforge should run");
        let message = diagnostics(&output);
        assert!(
            !output.status.success() && message.contains(expected),
            "{graph}: {message}"
        );
        fixture.assert_only_inputs_remain();
    }
    for (has_matte, channel, expected) in
        [(true, "luma", "mask-channel"), (false, "gray", "--mask")]
    {
        let output = fixture
            .quick(has_matte)
            .args(["--mask-channel", channel, "-o", "invalid.png"])
            .output()
            .expect("mforge quick Blend should run");
        let message = diagnostics(&output);
        assert!(
            !output.status.success() && message.contains(expected),
            "{channel}: {message}"
        );
        fixture.assert_only_inputs_remain();
    }
}
