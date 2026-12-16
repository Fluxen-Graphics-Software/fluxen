#![cfg(feature = "media")]

use std::{
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("mforge-glow-cli-{}-{id}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        Self(root)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn glow_is_discoverable_and_validates_values_without_a_gpu() {
    let binary = env!("CARGO_BIN_EXE_mforge");
    let output = Command::new(binary)
        .args(["filters", "glow", "--format", "json"])
        .env("WGPU_BACKEND", "invalid-test-backend")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let catalog: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(catalog[0]["name"], "glow");

    let output = Command::new(binary)
        .args([
            "-i",
            "base=still:missing.png",
            "-vf",
            "glow=radius=32",
            "--print-graph",
        ])
        .env("WGPU_BACKEND", "invalid-test-backend")
        .output()
        .unwrap();
    assert!(!output.status.success());
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(error.contains("radius"), "{error}");
}

#[test]
fn glow_cli_creates_a_halo_and_preserves_source_alpha() {
    let directory = Scratch::new();
    let input = directory.0.join("source.png");
    let output = directory.0.join("glow.png");
    let mut source = image::RgbaImage::from_pixel(17, 13, image::Rgba([0, 0, 0, 180]));
    source.put_pixel(8, 6, image::Rgba([255, 128, 32, 255]));
    source.put_pixel(8, 5, image::Rgba([117, 99, 23, 0]));
    source.save(&input).unwrap();

    let execution = Command::new(env!("CARGO_BIN_EXE_mforge"))
        .args([
            "-i",
            &format!("base=still:{}", input.display()),
            "-vf",
            "glow=radius=3:intensity=1:gate=0.3:mode=add",
            "-o",
        ])
        .arg(&output)
        .output()
        .unwrap();
    let error = String::from_utf8_lossy(&execution.stderr);
    assert!(execution.status.success(), "{error}");
    let rendered = image::open(output).unwrap().to_rgba8();
    assert_eq!(rendered.dimensions(), source.dimensions());
    assert_eq!(
        rendered.get_pixel(8, 5),
        source.get_pixel(8, 5),
        "hidden RGB must be retained"
    );
    assert!(
        rendered.get_pixel(7, 6)[0] > 0,
        "adjacent covered pixel must receive the halo"
    );
    assert_eq!(rendered.get_pixel(0, 0), source.get_pixel(0, 0));
    for (actual, input) in rendered.pixels().zip(source.pixels()) {
        assert_eq!(actual[3], input[3], "Glow preserves alpha");
    }
}
