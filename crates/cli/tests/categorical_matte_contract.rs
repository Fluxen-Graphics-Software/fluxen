#![cfg(feature = "media")]

use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

const WIDTH: u32 = 17;
const HEIGHT: u32 = 13;
const LEFT_ID: u32 = u32::MAX - 1;
const RIGHT_ID: u32 = u32::MAX;
const BLEND_MAX: &str =
    "[base][foreground][matte]blend=mode=normal:mask-channel=labels:mask-label=4294967295[out]";

#[test]
fn categorical_blend_quick_command_matches_the_explicit_graph() {
    let fixture = FixtureDirectory::new();
    let expected = fixture.render(BLEND_MAX, "graph.png");
    let result = Command::new(env!("CARGO_BIN_EXE_mforge"))
        .current_dir(&fixture.0)
        .env("MOTIONFORGE_REQUIRE_GPU", "1")
        .args([
            "blend",
            "--base",
            "base.png",
            "--foreground",
            "foreground.png",
            "--mask",
            "regions.mflabel",
            "--mask-channel",
            "labels",
            "--mask-label",
            "4294967295",
            "-o",
            "quick.png",
        ])
        .output()
        .expect("start native quick categorical Blend");
    assert!(result.status.success(), "{}", diagnostics(&result));
    assert_eq!(
        image::open(fixture.0.join("quick.png"))
            .unwrap()
            .into_rgba8(),
        expected
    );
}

struct FixtureDirectory(PathBuf);

impl FixtureDirectory {
    fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "mforge-categorical-matte-{}-{id}",
            std::process::id()
        ));
        fs::create_dir(&directory).expect("reserve categorical matte test directory");
        let fixture = Self(directory);
        for (name, level) in [("base.png", 0_u8), ("foreground.png", 255)] {
            let pixels = [level, level, level, 255].repeat((WIDTH * HEIGHT) as usize);
            image::save_buffer(
                fixture.0.join(name),
                &pixels,
                WIDTH,
                HEIGHT,
                image::ColorType::Rgba8,
            )
            .expect("write opaque RGBA8 compositing fixture");
        }
        fixture.write_labels(&v1_labels(2, 1, &[LEFT_ID, RIGHT_ID]));
        fixture
    }

    fn write_labels(&self, bytes: &[u8]) {
        fs::write(self.0.join("regions.mflabel"), bytes).expect("write native categorical labels");
    }

    fn command(&self, base: &str, matte: &str, expression: &str) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_mforge"));
        command.current_dir(&self.0).args([
            "-i",
            base,
            "-i",
            "foreground=still:foreground.png",
            "-i",
            matte,
            "--filter-complex",
            expression,
            "-map",
            "[out]",
        ]);
        command
    }

    fn fixture_command(&self, expression: &str) -> Command {
        self.command(
            "base=still:base.png",
            "matte=labels:regions.mflabel",
            expression,
        )
    }

    fn render(&self, expression: &str, destination: &str) -> image::RgbaImage {
        let mut command = self.fixture_command(expression);
        command.env("MOTIONFORGE_REQUIRE_GPU", "1");
        if cfg!(target_os = "macos") {
            command.env("WGPU_BACKEND", "metal");
        }
        let output = command
            .args(["-o", destination])
            .output()
            .expect("start native categorical Blend");
        assert!(
            output.status.success(),
            "render {expression}: {}",
            diagnostics(&output)
        );
        let image = image::open(self.0.join(destination))
            .expect("decode published categorical matte image")
            .into_rgba8();
        assert_eq!(image.dimensions(), (WIDTH, HEIGHT));
        image
    }

    fn assert_only_inputs_remain(&self) {
        let mut files = fs::read_dir(&self.0)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect::<Vec<_>>();
        files.sort_unstable();
        assert_eq!(files, ["base.png", "foreground.png", "regions.mflabel"]);
    }
}

impl Drop for FixtureDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn v1_labels(width: u32, height: u32, labels: &[u32]) -> Vec<u8> {
    let mut bytes = b"MFLABEL\0".to_vec();
    bytes.extend(
        [1, width, height, 0]
            .into_iter()
            .chain(labels.iter().copied())
            .flat_map(u32::to_le_bytes),
    );
    bytes
}

fn diagnostics(output: &Output) -> String {
    format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn invalid_output(mut command: Command) -> Output {
    command
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .args(["-o", "unpublished.png"])
        .output()
        .expect("start categorical matte validation")
}

fn assert_coverage(image: &image::RgbaImage, inside: impl Fn(u32, u32) -> bool) {
    for (x, y, pixel) in image.enumerate_pixels() {
        let expected = if inside(x, y) { 255 } else { 0 };
        assert_eq!(
            pixel.0,
            [expected, expected, expected, 255],
            "exact mask coverage and opaque composite alpha at ({x},{y})"
        );
    }
}

#[test]
fn categorical_blend_picks_the_positive_neighbor_at_a_center_tie_with_exact_u32_labels() {
    let fixture = FixtureDirectory::new();
    let maximum = fixture.render(BLEND_MAX, "maximum.png");
    let adjacent = fixture.render(
        "[base][foreground][matte]blend=mode=normal:mask-channel=labels:mask-fit=contain:mask-label=4294967294[out]",
        "adjacent.png",
    );

    // At scale 8.5 the source's two halves separate at destination edge coordinate 8.5.
    // Destination x=8 has center 8.5 and must select the larger x source index.
    assert_coverage(&maximum, |x, y| x >= 8 && (2..=10).contains(&y));
    assert_coverage(&adjacent, |x, y| x < 8 && (2..=10).contains(&y));
    assert_eq!(maximum.get_pixel(7, 6).0, [0, 0, 0, 255]);
    assert_eq!(maximum.get_pixel(8, 6).0, [255; 4]);
}

#[test]
fn categorical_blend_applies_signed_fit_offsets_and_never_selects_zero_outside() {
    let fixture = FixtureDirectory::new();
    fixture.write_labels(&v1_labels(2, 1, &[0, RIGHT_ID]));
    let output = fixture.render(
        "[base][foreground][matte]blend=mode=normal:mask-channel=labels:mask-label=0:mask-fit=contain:mask-x=3:mask-y=-2[out]",
        "translated.png",
    );

    // A +3,-2 translation moves the left label to edge coordinates [3,11.5) and [0.25,8.75).
    // A real zero category remains selectable inside the fit and contributes no alpha outside it.
    assert_coverage(&output, |x, y| (3..=10).contains(&x) && y <= 8);
}

#[test]
fn categorical_blend_rejects_malformed_artifacts_before_publishing() {
    let fixture = FixtureDirectory::new();
    let valid = v1_labels(2, 1, &[LEFT_ID, RIGHT_ID]);
    let altered = |offset: usize, word: u32| {
        let mut bytes = valid.clone();
        bytes[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
        bytes
    };
    let mut long = valid.clone();
    long.push(0);
    for (case, bytes, hints) in [
        (
            "magic",
            altered(0, 0),
            &["magic", "signature", "header"][..],
        ),
        ("version", altered(8, 2), &["version"][..]),
        (
            "zero width",
            altered(12, 0),
            &["dimension", "extent", "width"][..],
        ),
        ("status", altered(20, 1), &["status"][..]),
        (
            "short header",
            valid[..15].to_vec(),
            &["short", "header", "length", "bytes"][..],
        ),
        (
            "short payload",
            valid[..28].to_vec(),
            &["short", "length", "bytes"][..],
        ),
        (
            "long payload",
            long,
            &["long", "length", "bytes", "trailing"][..],
        ),
    ] {
        fixture.write_labels(&bytes);
        let output = invalid_output(fixture.fixture_command(BLEND_MAX));
        let diagnostic = diagnostics(&output).to_ascii_lowercase();
        assert!(
            !output.status.success(),
            "accepted malformed {case}: {diagnostic}"
        );
        assert!(
            hints.iter().any(|hint| diagnostic.contains(hint)),
            "wrong diagnostic for malformed {case}: {diagnostic}"
        );
        assert!(
            !diagnostic.contains("unsupported mask-channel value"),
            "artifact validation must run after recognizing the categorical operation: {diagnostic}"
        );
        fixture.assert_only_inputs_remain();
    }
}

#[test]
fn categorical_blend_rejects_mismatched_pad_source_selector_and_moving_graph() {
    let fixture = FixtureDirectory::new();
    for (base, matte, expression, explanation) in [
        (
            "base=still:base.png",
            "matte=labels:regions.mflabel",
            "[base][foreground][matte]blend=mode=normal:mask-channel=labels[out]",
            "missing selector",
        ),
        (
            "base=still:base.png",
            "matte=labels:regions.mflabel",
            "[base][foreground][matte]blend=mode=normal:mask-channel=labels:mask-label=4294967296[out]",
            "selector outside u32",
        ),
        (
            "base=still:base.png",
            "matte=labels:regions.mflabel",
            "[base][foreground][matte]blend=mode=normal:mask-channel=alpha[out]",
            "label data on an alpha matte",
        ),
        (
            "base=still:base.png",
            "matte=still:foreground.png",
            BLEND_MAX,
            "image input on a categorical matte",
        ),
        (
            "base=still:base.png",
            "matte=labels:missing.mflabel",
            BLEND_MAX,
            "nonexistent label source",
        ),
        (
            "base=still:base.png",
            "matte=labels:regions.mflabel",
            "[matte]sobel[out]",
            "label input used by a non-Blend operation",
        ),
        (
            "base=still:base.png",
            "matte=labels:regions.mflabel",
            "[base]sobel[out]",
            "unbound categorical source",
        ),
        (
            "base=still:base.png",
            "matte=labels:regions.mflabel",
            "[matte][foreground][base]blend=mode=normal:mask-channel=labels:mask-label=1[out]",
            "label input used on the background pad",
        ),
        (
            "base=not-decoded.mp4",
            "matte=labels:regions.mflabel",
            BLEND_MAX,
            "moving graph",
        ),
    ] {
        let output = invalid_output(fixture.command(base, matte, expression));
        let diagnostic = diagnostics(&output).to_ascii_lowercase();
        assert!(!output.status.success(), "{explanation}: {diagnostic}");
        assert!(
            diagnostic.contains("label") || diagnostic.contains("matte"),
            "{explanation}: expected typed matte rejection, got {diagnostic}"
        );
        fixture.assert_only_inputs_remain();
    }
}

#[test]
fn categorical_blend_leaves_an_occupied_output_untouched() {
    let fixture = FixtureDirectory::new();
    let path = fixture.0.join("unpublished.png");
    let sentinel = b"pre-existing output\n";
    fs::write(&path, sentinel).unwrap();

    let output = invalid_output(fixture.fixture_command(BLEND_MAX));
    let diagnostic = diagnostics(&output).to_ascii_lowercase();
    assert!(!output.status.success(), "accepted occupied destination");
    assert!(
        diagnostic.contains("exist") && diagnostic.contains("unpublished.png"),
        "expected occupied-destination diagnostic before rendering: {diagnostic}"
    );
    assert_eq!(fs::read(&path).unwrap(), sentinel);
    fs::remove_file(&path).unwrap();
    fixture.assert_only_inputs_remain();
}
