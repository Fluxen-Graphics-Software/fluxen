#![cfg(feature = "media")]

use std::{path::PathBuf, process::Command};

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn bloom_cli_has_multiscale_output_and_preserves_alpha() {
    let dir =
        Scratch(std::env::temp_dir().join(format!("mforge-bloom-cli-{}", std::process::id())));
    std::fs::create_dir_all(&dir.0).unwrap();
    let input_path = dir.0.join("source.png");
    let output_path = dir.0.join("bloom.png");
    let mut input = image::RgbaImage::from_pixel(17, 13, image::Rgba([0, 0, 0, 162]));
    for y in 4..8 {
        for x in 6..10 {
            input.put_pixel(x, y, image::Rgba([255, 224, 190, 255]));
        }
    }
    input.put_pixel(0, 0, image::Rgba([70, 41, 20, 0]));
    input.save(&input_path).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_mforge"))
        .args([
            "-i",
            &format!("base=still:{}", input_path.display()),
            "-vf",
            "bloom=radius=4:intensity=2:threshold=0.3:knee=0.15",
            "-o",
        ])
        .arg(&output_path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let output = image::open(&output_path).unwrap().into_rgba8();
    assert_eq!(output.dimensions(), input.dimensions());
    assert!(
        output.get_pixel(3, 6)[0] > 0,
        "Bloom must reach beyond the source highlight"
    );
    assert_eq!(output.get_pixel(0, 0), input.get_pixel(0, 0));
    for (after, before) in output.pixels().zip(input.pixels()) {
        assert_eq!(after[3], before[3], "source coverage");
    }
}
