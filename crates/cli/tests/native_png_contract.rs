#![cfg(feature = "native-png")]

use std::{
    fs,
    io::Cursor,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

const WIDTH: u32 = 17;
const HEIGHT: u32 = 13;
const NEEDS_MEDIA: i32 = 78;

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "mforge-native-png-contract-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path).unwrap();
        let plate = [10, 30, 80, 255].repeat((WIDTH * HEIGHT) as usize);
        let foreground = [100, 90, 65, 255].repeat((WIDTH * HEIGHT) as usize);
        for (name, pixels) in [("plate.png", plate), ("foreground.png", foreground)] {
            fs::write(path.join(name), png(&pixels)).unwrap();
        }
        let mut labels = b"MFLABEL\0".to_vec();
        for word in [1, WIDTH, HEIGHT, 0] {
            labels.extend_from_slice(&word.to_le_bytes());
        }
        for index in 0..WIDTH * HEIGHT {
            let label = if index % 2 == 0 {
                u32::MAX
            } else {
                u32::MAX - 256
            };
            labels.extend_from_slice(&label.to_le_bytes());
        }
        fs::write(path.join("regions.mflabel"), labels).unwrap();
        Self(path)
    }

    fn command(&self, output: &Path) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_mforge-png"));
        command.args([
            "-i", &format!("base=still:{}", self.0.join("plate.png").display()),
            "-i", &format!("front=still:{}", self.0.join("foreground.png").display()),
            "-i", &format!("regions=labels:{}", self.0.join("regions.mflabel").display()),
            "-filter-complex", "[base][front][regions]blend=mode=normal:mask-channel=labels:mask-label=4294967295[out]",
            "-map", "[out]", "-o",
        ]).arg(output);
        command
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn png(pixels: &[u8]) -> Vec<u8> {
    png_with_extent(WIDTH, HEIGHT, pixels)
}

fn png_with_extent(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut encoder = png::Encoder::new(&mut bytes, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_source_gamma(png::ScaledFloat::from_scaled(45455));
    encoder.set_source_chromaticities(png::SourceChromaticities::new(
        (0.3127, 0.329),
        (0.64, 0.33),
        (0.30, 0.60),
        (0.15, 0.06),
    ));
    encoder.set_pixel_dims(Some(png::PixelDimensions {
        xppu: 0,
        yppu: 1,
        unit: png::Unit::Unspecified,
    }));
    let mut writer = encoder.write_header().unwrap();
    writer
        .write_chunk(png::chunk::ChunkType(*b"cICP"), &[1, 1, 0, 1])
        .unwrap();
    writer.write_image_data(pixels).unwrap();
    writer.finish().unwrap();
    bytes
}

#[cfg(any(target_os = "linux", target_vendor = "apple"))]
#[test]
fn native_panorama_validates_layout_and_publishes_one_numbered_frame() {
    if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        eprintln!("SKIP native Panorama execution: set MOTIONFORGE_REQUIRE_GPU=1");
        return;
    }
    let fixture = Fixture::new();
    let originals = [
        include_bytes!("../../../examples/panorama/input/frame-001.png").as_slice(),
        include_bytes!("../../../examples/panorama/input/frame-002.png").as_slice(),
    ];
    let paths = [fixture.0.join("left.png"), fixture.0.join("right.png")];
    let mut corner_pixels = Vec::new();
    for (data, path) in originals.into_iter().zip(&paths) {
        let mut decoder = png::Decoder::new(Cursor::new(data)).read_info().unwrap();
        let mut pixels = vec![0; decoder.output_buffer_size().unwrap()];
        let frame = decoder.next_frame(&mut pixels).unwrap();
        assert_eq!((frame.width, frame.height), (512, 512));
        corner_pixels.push((pixels[..4].to_vec(), pixels[pixels.len() - 4..].to_vec()));
        fs::write(path, png_with_extent(512, 512, &pixels)).unwrap();
    }

    let render = |name: &str, width: u32, label: &str| {
        Command::new(env!("CARGO_BIN_EXE_mforge-png"))
            .args([
                "-i", &format!("left=still:{}", paths[0].display()),
                "-i", &format!("right=still:{}", paths[1].display()),
                "-filter-complex", &format!("[left][right]panorama=width={width}:height=512:origin-x=0:origin-y=0:feather=48[{label}]"),
                "-map", &format!("[{label}]"), "-o",
            ])
            .arg(fixture.0.join(name).join("mosaic-%03d.png"))
            .output()
            .unwrap()
    };
    let output_label = "__mforge_panorama_layout_0000";
    let result = render("accepted", 704, output_label);
    assert!(result.status.success(), "{}", stderr(&result));
    let diagnostics = stderr(&result);
    let base = diagnostics.find("input \"left\" placement (0, 0)").unwrap();
    let right = diagnostics
        .find("input \"right\" placement (192, 0)")
        .unwrap();
    assert!(base < right);
    let accepted = fixture.0.join("accepted");
    let names = fs::read_dir(&accepted)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect::<Vec<_>>();
    assert_eq!(names, ["mosaic-001.png"]);
    let artifact = accepted.join("mosaic-001.png");
    let png = fs::read(&artifact).unwrap();
    let mut reader = png::Decoder::new(Cursor::new(&png)).read_info().unwrap();
    let mut pixels = vec![0; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut pixels).unwrap();
    assert_eq!((frame.width, frame.height), (704, 512));
    assert_eq!(&pixels[..4], &corner_pixels[0].0);
    assert_eq!(&pixels[pixels.len() - 4..], &corner_pixels[1].1);
    assert!(
        pixels
            .as_chunks::<4>()
            .0
            .iter()
            .all(|pixel| pixel[3] == 255)
    );
    assert_eq!(render("accepted", 704, output_label).status.code(), Some(1));
    assert_eq!(fs::read(artifact).unwrap(), png);

    let rejected = render("rejected", 696, "out");
    assert_eq!(rejected.status.code(), Some(1), "{}", stderr(&rejected));
    assert!(stderr(&rejected).contains("Canvas"));
    assert!(!fixture.0.join("rejected").exists());
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn native_lens_flare_renders_a_regular_scene_and_preserves_alpha() {
    if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        eprintln!("SKIP native Lens Flare execution: set MOTIONFORGE_REQUIRE_GPU=1");
        return;
    }
    let fixture = Fixture::new();
    let plate = fixture.0.join("plate.png");
    fs::write(
        &plate,
        png(&[10, 30, 80, 173].repeat((WIDTH * HEIGHT) as usize)),
    )
    .unwrap();
    let scene = fixture.0.join("scene.json");
    fs::write(
        &scene,
        include_str!("../../../examples/optical_flare/scene.json"),
    )
    .unwrap();
    let destination = fixture.0.join("out.png");
    let result = Command::new(env!("CARGO_BIN_EXE_mforge-png"))
        .args([
            "-i",
            &format!("base=still:{}", plate.display()),
            "-filter-complex",
            &format!("[base]lens-flare=scene={}[out]", scene.display()),
            "-map",
            "[out]",
            "-o",
        ])
        .arg(&destination)
        .output()
        .unwrap();
    assert!(result.status.success(), "{}", stderr(&result));
    let mut reader = png::Decoder::new(Cursor::new(fs::read(destination).unwrap()))
        .read_info()
        .unwrap();
    let mut result = vec![0; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut result).unwrap();
    assert_eq!((frame.width, frame.height), (WIDTH, HEIGHT));
    let pixels = result.as_chunks::<4>().0;
    assert!(pixels.iter().all(|pixel| pixel[3] == 173));
    assert_eq!(pixels[0], [10, 30, 80, 173]);
    assert!(pixels.iter().any(|pixel| pixel[0] > 80));
}

#[test]
fn categorical_png_preserves_full_width_labels_and_exact_pixels() {
    if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        eprintln!("SKIP native PNG execution: set MOTIONFORGE_REQUIRE_GPU=1");
        return;
    }
    let fixture = Fixture::new();
    let destination = fixture.0.join("out.png");
    let result = fixture.command(&destination).output().unwrap();
    assert!(result.status.success(), "{}", stderr(&result));
    let output = fs::read(&destination).unwrap();
    let mut reader = png::Decoder::new(Cursor::new(&output)).read_info().unwrap();
    let metadata = reader.info();
    assert_eq!(metadata.gama_chunk.unwrap().into_scaled(), 45455);
    assert_eq!(
        metadata
            .coding_independent_code_points
            .unwrap()
            .color_primaries,
        1
    );
    assert_eq!(metadata.pixel_dims.unwrap().yppu, 1);
    let mut pixels = vec![0; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut pixels).unwrap();
    assert_eq!((frame.width, frame.height), (WIDTH, HEIGHT));
    for (index, pixel) in pixels.as_chunks::<4>().0.iter().enumerate() {
        let expected = if index % 2 == 0 {
            [100, 90, 65, 255]
        } else {
            [10, 30, 80, 255]
        };
        assert_eq!(*pixel, expected, "at pixel {index}");
    }
    let repeated = fixture.command(&destination).output().unwrap();
    assert_eq!(repeated.status.code(), Some(1), "{}", stderr(&repeated));
    assert_eq!(fs::read(destination).unwrap(), output);
}

#[test]
fn unsupported_requests_do_not_open_the_gpu_or_publish() {
    let fixture = Fixture::new();
    let destination = fixture.0.join("uncreated/out.png");
    for option in ["--report", "--animation"] {
        let result = fixture
            .command(&destination)
            .args([option, "ignored.json"])
            .env("WGPU_BACKEND", "invalid-backend")
            .output()
            .unwrap();
        assert_eq!(
            result.status.code(),
            Some(NEEDS_MEDIA),
            "{}",
            stderr(&result)
        );
    }
    let source = fixture.0.join("plate.png");
    let mut bytes = fs::read(&source).unwrap();
    bytes.push(0);
    fs::write(&source, &bytes).unwrap();
    let result = fixture
        .command(&destination)
        .env("WGPU_BACKEND", "invalid-backend")
        .output()
        .unwrap();
    assert_eq!(
        result.status.code(),
        Some(NEEDS_MEDIA),
        "{}",
        stderr(&result)
    );
    assert_eq!(fs::read(source).unwrap(), bytes);
    assert!(!destination.parent().unwrap().exists());
}

#[test]
fn admitted_request_distinguishes_failed_gpu_setup_from_fallback() {
    let fixture = Fixture::new();
    let destination = fixture.0.join("uncreated/out.png");
    let result = fixture
        .command(&destination)
        .env("WGPU_BACKEND", "invalid-backend")
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(1), "{}", stderr(&result));
    assert!(stderr(&result).contains("WGPU_BACKEND"));
    assert!(!destination.parent().unwrap().exists());
}

#[cfg(unix)]
fn bundle(fixture: &Fixture, media_source: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;

    let launcher = fixture.0.join("mforge");
    fs::copy(env!("CARGO_BIN_EXE_mforge-png"), &launcher).unwrap();
    let media = fixture.0.join("mforge-media");
    fs::write(&media, media_source).unwrap();
    fs::set_permissions(media, fs::Permissions::from_mode(0o755)).unwrap();
    launcher
}

#[cfg(unix)]
#[test]
fn bundled_invocation_inherits_original_arguments_stdin_and_exit_status() {
    use std::{io::Write, process::Stdio};

    let fixture = Fixture::new();
    let launcher = bundle(
        &fixture,
        "#!/bin/sh\nprintf '[%s]\\n' \"$@\"\ncat\nexit 23\n",
    );
    let args = [
        "--filter-complex-file",
        "-",
        "-map",
        "[out]",
        "-o",
        "has space.png",
    ];
    let mut child = Command::new(launcher)
        .args(args)
        .current_dir(&fixture.0)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"unread graph\n")
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert_eq!(output.status.code(), Some(23), "{}", stderr(&output));
    assert_eq!(
        output.stdout,
        b"[--filter-complex-file]\n[-]\n[-map]\n[[out]]\n[-o]\n[has space.png]\nunread graph\n"
    );
    assert!(output.stderr.is_empty());
}

#[cfg(unix)]
#[test]
fn bundled_native_gpu_failure_cannot_become_a_media_success() {
    let fixture = Fixture::new();
    let launcher = bundle(&fixture, "#!/bin/sh\nprintf unexpected-dispatch\nexit 0\n");
    let destination = fixture.0.join("uncreated/out.png");
    let original = fixture.command(&destination);
    let output = Command::new(launcher)
        .args(original.get_args())
        .env("WGPU_BACKEND", "invalid-backend")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    assert!(stderr(&output).contains("WGPU_BACKEND"));
    assert!(output.stdout.is_empty());
    assert!(!destination.parent().unwrap().exists());
}

#[cfg(unix)]
#[test]
fn bundled_panorama_delegates_protocol_paths_and_decoder_rejections() {
    let fixture = Fixture::new();
    let launcher = bundle(&fixture, "#!/bin/sh\nexit 23\n");
    fs::copy(
        fixture.0.join("plate.png"),
        fixture.0.join("file:alias.png"),
    )
    .unwrap();
    let mut corrupt = fs::read(fixture.0.join("plate.png")).unwrap();
    let kind = corrupt
        .windows(4)
        .position(|bytes| bytes == b"IDAT")
        .unwrap();
    let length = u32::from_be_bytes(corrupt[kind - 4..kind].try_into().unwrap()) as usize;
    corrupt[kind + 4 + length] ^= 1;
    fs::write(fixture.0.join("corrupt.png"), corrupt).unwrap();
    for source in ["file:alias.png", "corrupt.png"] {
        let output = Command::new(&launcher)
            .current_dir(&fixture.0)
            .args([
                "-i",
                &format!("left=still:{source}"),
                "-i",
                "right=still:foreground.png",
                "-filter-complex",
                "[left][right]panorama=width=64:height=64:feather=0[out]",
                "-map",
                "[out]",
                "-o",
                "not-created/output-%03d.png",
            ])
            .env("WGPU_BACKEND", "invalid-backend")
            .output()
            .unwrap();
        assert_eq!(
            output.status.code(),
            Some(23),
            "{source}: {}",
            stderr(&output)
        );
        assert!(!fixture.0.join("not-created").exists());
    }
}

#[cfg(target_vendor = "apple")]
#[test]
fn bundled_native_probe_preserves_aliased_regular_stdin_before_dispatch() {
    use std::os::unix::fs::symlink;

    let fixture = Fixture::new();
    let launcher = bundle(&fixture, "#!/bin/sh\ncat\nexit 23\n");
    let contents = b"caller input left unread\n";
    let stdin_path = fixture.0.join("stdin");
    fs::write(&stdin_path, contents).unwrap();
    let scene_alias = fixture.0.join("scene.json");
    let plate_alias = fixture.0.join("alias.png");
    symlink("/dev/fd/0", &scene_alias).unwrap();
    symlink("/dev/fd/0", &plate_alias).unwrap();
    let destination = fixture.0.join("out.png");
    for (plate, scene) in [
        (fixture.0.join("plate.png"), scene_alias.clone()),
        (plate_alias, scene_alias),
    ] {
        let output = Command::new(&launcher)
            .args([
                "-i",
                &format!("base=still:{}", plate.display()),
                "-filter-complex",
                &format!("[base]lens-flare=scene={}[out]", scene.display()),
                "-map",
                "[out]",
                "-o",
            ])
            .arg(&destination)
            .stdin(fs::File::open(&stdin_path).unwrap())
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(23), "{}", stderr(&output));
        assert_eq!(output.stdout, contents, "stdin was read through {plate:?}");
        assert!(!destination.exists());
    }
}

#[cfg(any(target_os = "linux", target_vendor = "apple"))]
#[test]
fn bundled_unsupported_graph_does_not_open_its_external_scene_before_dispatch() {
    use std::{
        thread,
        time::{Duration, Instant},
    };

    let fixture = Fixture::new();
    let launcher = bundle(&fixture, "#!/bin/sh\nexit 23\n");
    let scene = fixture.0.join("scene.fifo");
    assert!(
        Command::new("mkfifo")
            .arg(&scene)
            .status()
            .unwrap()
            .success()
    );
    let destination = fixture.0.join("uncreated/out.png");
    let expression = format!("[base]lens-flare=scene={}[out]", scene.display());
    let mut child = Command::new(launcher)
        .args([
            "-i",
            &format!("base=still:{}", fixture.0.join("plate.png").display()),
            "--filter-complex",
            &expression,
            "-map",
            "[out]",
            "-o",
        ])
        .arg(&destination)
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(3);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() >= deadline {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!("native admission opened the external scene instead of dispatching");
        }
        thread::sleep(Duration::from_millis(10));
    };
    assert_eq!(status.code(), Some(23));
    assert!(!destination.parent().unwrap().exists());
}
