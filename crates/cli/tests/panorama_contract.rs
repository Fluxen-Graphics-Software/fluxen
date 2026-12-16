#![cfg(feature = "media")]

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use motionforge::io::{FrameRate, FrameSequence, FrameStream, Input};

struct TestDirectory(PathBuf);

static TEST_DIRECTORY_COUNTER: AtomicU64 = AtomicU64::new(0);

impl TestDirectory {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock should be after Unix epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "mforge-panorama-{}-{nonce}-{}",
            std::process::id(),
            TEST_DIRECTORY_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).expect("test directory should be created");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn panorama_inputs() -> Vec<String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/panorama/input");
    (0..9)
        .map(|index| {
            format!(
                "capture{index}=still:{}",
                root.join(format!("frame-{:03}.png", index + 1)).display()
            )
        })
        .collect()
}

fn panorama_arguments(output_pattern: &Path, width: u32, height: u32) -> Vec<String> {
    let mut arguments = vec!["-i".to_owned()];
    for (index, input) in panorama_inputs().into_iter().enumerate() {
        if index != 0 {
            arguments.push("-i".to_owned());
        }
        arguments.push(input);
    }
    arguments.extend([
        "-filter-complex".to_owned(),
        "[capture0][capture8][capture1][capture6][capture3][capture5][capture2][capture7][capture4]panorama=width=".to_owned()
            + &width.to_string()
            + ":height="
            + &height.to_string()
            + ":origin-x=0:origin-y=0:feather=48[pano];[pano]sobel[edges]",
        "-map".to_owned(),
        "[edges]".to_owned(),
        "-o".to_owned(),
        output_pattern.to_string_lossy().into_owned(),
    ]);
    arguments
}

fn run_cli_required_metal(arguments: &[String]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mforge"))
        .args(arguments)
        .env("WGPU_BACKEND", "metal")
        .env("MOTIONFORGE_REQUIRE_GPU", "1")
        .output()
        .expect("mforge process should start")
}

fn output_text(output: &Output) -> String {
    format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

#[test]
fn all_still_panorama_composes_with_sobel_and_publishes_one_image() {
    let directory = TestDirectory::new();
    let output_pattern = directory.path().join("render/frame-%03d.png");
    let arguments = panorama_arguments(&output_pattern, 896, 896);
    let output = run_cli_required_metal(&arguments);
    let text = output_text(&output);
    assert!(
        output.status.success(),
        "all-still Panorama graph should run once through GraphSession:\n{text}"
    );
    let placement_positions = [0, 8, 1, 6, 3, 5, 2, 7, 4]
        .into_iter()
        .map(|index| {
            text.find(&format!("input \"capture{index}\" placement"))
                .unwrap_or_else(|| {
                    panic!("missing caller-order placement for capture{index}: {text}")
                })
        })
        .collect::<Vec<_>>();
    assert!(
        placement_positions.windows(2).all(|pair| pair[0] < pair[1]),
        "Panorama placement report must preserve the graph input label order:\n{text}"
    );

    let image_path = directory.path().join("render/frame-001.png");
    assert!(
        image_path.is_file(),
        "expected output image at {}",
        image_path.display()
    );
    let mut stream = FrameSequence::open_auto(
        Input::sequence(&output_pattern, FrameRate::new(1, 1).unwrap(), 1),
        None,
    )
    .expect("the CLI output should decode as a PNG sequence");
    let frame = stream
        .next_envelope()
        .expect("first output frame should decode")
        .expect("exactly one output frame should exist");
    let image = frame.packed().expect("output should be packed RGBA8");
    assert_eq!((image.width, image.height), (896, 896));
    assert!(image.pixels.iter().any(|pixel| *pixel != 0));
    assert!(
        stream
            .next_envelope()
            .expect("there should be no second output frame")
            .is_none()
    );
}

#[test]
fn failed_panorama_layout_does_not_publish_an_image() {
    let directory = TestDirectory::new();
    let output_pattern = directory.path().join("failed/frame-%03d.png");
    let arguments = panorama_arguments(&output_pattern, 32, 32);
    let output = run_cli_required_metal(&arguments);
    let text = output_text(&output);
    assert!(
        !output.status.success(),
        "canvas that cannot contain the panorama unexpectedly succeeded:\n{text}"
    );
    assert!(
        text.to_ascii_lowercase().contains("canvas"),
        "failure should identify the invalid canvas layout:\n{text}"
    );
    assert!(
        !directory.path().join("failed").exists(),
        "a failed layout must not publish a partial image sequence"
    );
}
