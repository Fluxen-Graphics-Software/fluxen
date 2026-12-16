#![cfg(feature = "media")]

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use image::{Rgba, RgbaImage};

struct TestDirectory(PathBuf);

impl TestDirectory {
    fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let sequence = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "mforge-quick-{}-{nonce}-{sequence}",
            std::process::id()
        ));
        fs::create_dir(&path).expect("create quick command fixture directory");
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

fn path_arg(path: &Path) -> &str {
    path.to_str().expect("fixture path should be UTF-8")
}

fn run(arguments: &[&str], require_gpu: bool) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mforge"));
    command.args(arguments);
    if require_gpu {
        command.env("MOTIONFORGE_REQUIRE_GPU", "1");
        if cfg!(target_os = "macos") {
            command.env("WGPU_BACKEND", "metal");
        }
    }
    command.output().expect("start mforge subprocess")
}

fn diagnostics(output: &Output) -> String {
    format!(
        "exit: {}\nstdout: {}\nstderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn run_gpu(arguments: &[&str]) {
    let output = run(arguments, true);
    assert!(
        output.status.success(),
        "expected successful mforge invocation {arguments:?}\n{}",
        diagnostics(&output)
    );
}

fn assert_matching_pngs(quick_path: &Path, graph_path: &Path) {
    let quick = image::open(quick_path)
        .unwrap_or_else(|error| panic!("decode quick output {quick_path:?}: {error}"))
        .into_rgba8();
    let graph = image::open(graph_path)
        .unwrap_or_else(|error| panic!("decode graph output {graph_path:?}: {error}"))
        .into_rgba8();
    assert_eq!(quick.dimensions(), graph.dimensions());
    assert!(
        quick.as_raw() == graph.as_raw(),
        "decoded pixels differ for {quick_path:?} and {graph_path:?}"
    );
}

fn textured_fixture(width: u32, height: u32) -> RgbaImage {
    RgbaImage::from_fn(width, height, |x, y| {
        let x = x as f32;
        let y = y as f32;
        Rgba([
            (128.0 + 70.0 * (x * 0.13).sin() + 24.0 * ((x + y) * 0.035).sin()).round() as u8,
            (128.0 + 68.0 * (y * 0.12).cos() + 20.0 * ((x - y) * 0.041).sin()).round() as u8,
            (128.0 + 62.0 * ((x + y) * 0.075).cos() + 24.0 * (x * 0.043).sin()).round() as u8,
            255,
        ])
    })
}

#[test]
fn quick_commands_are_discoverable_in_headless_help() {
    let root_help = run(&["--help"], false);
    assert!(root_help.status.success(), "{}", diagnostics(&root_help));
    let root_help = String::from_utf8_lossy(&root_help.stdout);
    for (command, option) in [
        ("process", "--vf"),
        ("blend", "--foreground"),
        ("multifocus", "--levels"),
        ("panorama", "--width"),
    ] {
        assert!(
            root_help
                .lines()
                .any(|line| line.split_whitespace().next() == Some(command)),
            "root help does not list {command}:\n{root_help}"
        );
        let help = run(&[command, "--help"], false);
        assert!(help.status.success(), "{}", diagnostics(&help));
        let help = String::from_utf8_lossy(&help.stdout);
        assert!(
            help.contains(option),
            "{command} help omitted {option}:\n{help}"
        );
        assert!(
            help.contains("--output"),
            "{command} help omitted --output:\n{help}"
        );
    }
}

#[test]
fn quick_commands_reject_invalid_invocations_without_publishing() {
    let directory = TestDirectory::new();
    let path = directory.file("never-written.png");
    for (mut args, diagnostic) in [
        (
            vec!["process", "-i", "missing.png", "-vf", "[base]sobel[out]"],
            "label",
        ),
        (
            vec![
                "blend",
                "--base",
                "missing.png",
                "--foreground",
                "also-missing.png",
                "--opacity",
                "1.25",
            ],
            "opacity",
        ),
        (vec!["multifocus", "-i", "missing.png"], "input"),
        (
            vec!["panorama", "-i", "missing.png", "--width", "32"],
            "height",
        ),
        (
            vec![
                "panorama",
                "-i",
                "moving.mkv",
                "--width",
                "32",
                "--height",
                "32",
            ],
            "still",
        ),
    ] {
        args.extend(["-o", path_arg(&path)]);
        let output = run(&args, false);
        let text = diagnostics(&output);
        assert!(
            !output.status.success(),
            "invalid command succeeded: {args:?}\n{text}"
        );
        assert!(
            text.to_ascii_lowercase().contains(diagnostic),
            "expected {diagnostic:?} diagnostic for {args:?}\n{text}"
        );
        assert!(!path.exists(), "invalid command published {path:?}");
    }
    assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 0);
}

#[test]
fn process_matches_the_equivalent_implicit_graph() {
    let directory = TestDirectory::new();
    let input = directory.file("capture [key]=example.png");
    textured_fixture(17, 13).save(&input).unwrap();
    let quick = directory.file("quick.png");
    let graph = directory.file("graph.png");
    let chain = "exposure=stops=0.5,sobel";
    run_gpu(&[
        "process",
        "-i",
        path_arg(&input),
        "-vf",
        chain,
        "-o",
        path_arg(&quick),
    ]);
    run_gpu(&[
        "-i",
        &format!("base=still:{}", path_arg(&input)),
        "-vf",
        chain,
        "-o",
        path_arg(&graph),
    ]);
    assert_matching_pngs(&quick, &graph);
}

#[test]
fn blend_matches_the_equivalent_graph_with_a_fitted_matte() {
    let directory = TestDirectory::new();
    let base = directory.file("base.png");
    let foreground = directory.file("foreground.png");
    let mask = directory.file("mask.png");
    textured_fixture(17, 13).save(&base).unwrap();
    RgbaImage::from_pixel(17, 13, Rgba([96, 182, 42, 255]))
        .save(&foreground)
        .unwrap();
    RgbaImage::from_fn(7, 5, |x, y| Rgba([255, 255, 255, (x * 19 + y * 29) as u8]))
        .save(&mask)
        .unwrap();
    let quick = directory.file("quick.png");
    let graph = directory.file("graph.png");
    run_gpu(&[
        "blend",
        "--base",
        path_arg(&base),
        "--foreground",
        path_arg(&foreground),
        "--mask",
        path_arg(&mask),
        "--mode",
        "screen",
        "--opacity",
        "0.6",
        "--mask-fit",
        "contain",
        "--mask-x=-1",
        "--mask-y",
        "2",
        "-o",
        path_arg(&quick),
    ]);
    run_gpu(&[
        "-i",
        &format!("base=still:{}", path_arg(&base)),
        "-i",
        &format!("foreground=still:{}", path_arg(&foreground)),
        "-i",
        &format!("mask=still:{}", path_arg(&mask)),
        "-filter-complex",
        "[base][foreground][mask]blend=mode=screen:opacity=0.6:mask-fit=contain:mask-x=-1:mask-y=2[out]",
        "-map",
        "[out]",
        "-o",
        path_arg(&graph),
    ]);
    assert_matching_pngs(&quick, &graph);
}

#[test]
fn quick_overwrite_process_replaces_an_occupied_png_and_matches_the_graph() {
    let directory = TestDirectory::new();
    let input = directory.file("source [capture].png");
    let quick = directory.file("quick.png");
    let graph = directory.file("graph.png");
    let source = textured_fixture(17, 13);
    source.save(&input).unwrap();
    RgbaImage::from_pixel(1, 1, Rgba([18, 35, 49, 151]))
        .save(&quick)
        .unwrap();
    let previous = fs::read(&quick).unwrap();
    let chain = "exposure=stops=1";
    let mut arguments = vec![
        "process",
        "-i",
        path_arg(&input),
        "-vf",
        chain,
        "-o",
        path_arg(&quick),
    ];
    let refused = run(&arguments, false);
    assert!(!refused.status.success());
    assert!(
        diagnostics(&refused).contains("already exists"),
        "{}",
        diagnostics(&refused)
    );
    assert_eq!(fs::read(&quick).unwrap(), previous);
    assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 2);

    arguments.push("--overwrite");
    run_gpu(&arguments);
    run_gpu(&[
        "-i",
        &format!("base=still:{}", path_arg(&input)),
        "-vf",
        chain,
        "-o",
        path_arg(&graph),
    ]);
    assert_matching_pngs(&quick, &graph);
    let actual = image::open(&quick).unwrap().into_rgba8();
    assert_eq!(actual.dimensions(), (17, 13));
    for (index, (pixel, input)) in actual.pixels().zip(source.pixels()).enumerate() {
        assert_eq!(
            pixel.0,
            [
                input[0].saturating_mul(2),
                input[1].saturating_mul(2),
                input[2].saturating_mul(2),
                input[3]
            ],
            "one-stop exposure at pixel {index}"
        );
    }
    assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 3);
}

#[test]
fn quick_overwrite_blend_replaces_an_occupied_png_with_opaque_foreground() {
    let directory = TestDirectory::new();
    let base = directory.file("base.png");
    let foreground = directory.file("foreground.png");
    let output = directory.file("result.png");
    textured_fixture(17, 13).save(&base).unwrap();
    let foreground_image = RgbaImage::from_pixel(17, 13, Rgba([96, 182, 42, 255]));
    foreground_image.save(&foreground).unwrap();
    RgbaImage::from_pixel(1, 1, Rgba([18, 35, 49, 151]))
        .save(&output)
        .unwrap();

    run_gpu(&[
        "blend",
        "--base",
        path_arg(&base),
        "--foreground",
        path_arg(&foreground),
        "--mode",
        "normal",
        "--opacity",
        "1",
        "-o",
        path_arg(&output),
        "--overwrite",
    ]);
    // Normal compositing at full opacity must exactly cover the base with the opaque foreground.
    assert_matching_pngs(&output, &foreground);
    assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 3);
}

#[test]
fn multifocus_matches_the_equivalent_still_stack_graph() {
    let directory = TestDirectory::new();
    let near = directory.file("near-100%.png");
    let far = directory.file("far.png");
    let fixture = textured_fixture(128, 96);
    fixture.save(&near).unwrap();
    fixture.save(&far).unwrap();
    let quick = directory.file("quick.png");
    let graph = directory.file("graph.png");
    run_gpu(&[
        "multifocus",
        "-i",
        &format!("still:{}", path_arg(&near)),
        "-i",
        path_arg(&far),
        "--auto-crop=false",
        "--sharpness",
        "0",
        "--levels",
        "3",
        "-o",
        path_arg(&quick),
    ]);
    run_gpu(&[
        "-i",
        &format!("near=still:{}", path_arg(&near)),
        "-i",
        &format!("far=still:{}", path_arg(&far)),
        "-filter-complex",
        "[near][far]multifocus=auto-crop=false:sharpness=0:levels=3[out]",
        "-map",
        "[out]",
        "-o",
        path_arg(&graph),
    ]);
    assert_matching_pngs(&quick, &graph);
}

#[test]
fn multifocus_numbered_stack_uses_every_capture_in_numeric_order() {
    let directory = TestDirectory::new();
    let fixture = textured_fixture(128, 96);
    let mut captures = Vec::new();
    for index in [3, 1, 2] {
        let path = directory.file(&format!("focus-{index:03}.png"));
        let mut capture = fixture.clone();
        for pixel in capture.pixels_mut() {
            for channel in &mut pixel.0[..3] {
                *channel = *channel / 2 + index as u8 * 12;
            }
        }
        capture.save(&path).unwrap();
        captures.push((index, path));
    }
    captures.sort_by_key(|(index, _)| *index);
    fixture.save(directory.file("focus-other.png")).unwrap();
    let pattern = directory.file("focus-%03d.png");
    let stack = directory.file("numbered.png");
    let explicit = directory.file("explicit.png");
    let settings = ["--auto-crop=false", "--sharpness", "0", "--levels", "3"];
    let mut numbered = vec!["multifocus", "-i", path_arg(&pattern)];
    numbered.extend(settings);
    numbered.extend(["-o", path_arg(&stack)]);
    run_gpu(&numbered);
    let mut ordered = vec!["multifocus"];
    for (_, path) in &captures {
        ordered.extend(["-i", path_arg(path)]);
    }
    ordered.extend(settings);
    ordered.extend(["-o", path_arg(&explicit)]);
    run_gpu(&ordered);
    assert_matching_pngs(&stack, &explicit);

    fs::write(&captures[2].1, b"invalid third capture").unwrap();
    let missing = directory.file("invalid.png");
    *numbered.last_mut().unwrap() = path_arg(&missing);
    let invalid = run(&numbered, false);
    assert_eq!(invalid.status.code(), Some(1), "{}", diagnostics(&invalid));
    assert!(
        diagnostics(&invalid).contains("focus-003.png"),
        "{}",
        diagnostics(&invalid)
    );
    assert!(!missing.exists());
}

#[test]
fn multifocus_numbered_stack_rejects_gaps_before_gpu_or_publication() {
    let directory = TestDirectory::new();
    for name in ["capture-1.png", "capture-2.png", "capture-4.png"] {
        fs::write(directory.file(name), b"unused invalid image").unwrap();
    }
    let pattern = directory.file("capture-%d.png");
    let output = directory.file("result.png");
    let result = run(
        &[
            "multifocus",
            "-i",
            path_arg(&pattern),
            "-o",
            path_arg(&output),
        ],
        false,
    );
    assert!(!result.status.success());
    assert!(
        diagnostics(&result).contains("missing capture 3"),
        "{}",
        diagnostics(&result)
    );
    assert!(!output.exists());
}

#[test]
fn panorama_matches_the_equivalent_single_capture_graph() {
    let directory = TestDirectory::new();
    let capture = directory.file("capture.png");
    textured_fixture(32, 32).save(&capture).unwrap();
    let quick = directory.file("quick.png");
    let graph = directory.file("graph.png");
    run_gpu(&[
        "panorama",
        "-i",
        path_arg(&capture),
        "--width",
        "40",
        "--height",
        "40",
        "--origin-x=-2",
        "--origin-y=-1",
        "--feather",
        "4",
        "-o",
        path_arg(&quick),
    ]);
    run_gpu(&[
        "-i",
        &format!("capture=still:{}", path_arg(&capture)),
        "-filter-complex",
        "[capture]panorama=width=40:height=40:origin-x=-2:origin-y=-1:feather=4[out]",
        "-map",
        "[out]",
        "-o",
        path_arg(&graph),
    ]);
    assert_matching_pngs(&quick, &graph);
}
