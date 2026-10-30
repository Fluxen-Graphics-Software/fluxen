use std::time::Instant;

use motionforge::scientific::{BinaryMask, distance_transform};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let samples = std::env::var("MOTIONFORGE_EDT_BENCH_SAMPLES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(5);

    for (width, height) in [(256, 256), (512, 512), (1024, 768), (1920, 1080)] {
        for pattern in ["single_seed", "sparse_grid", "checkerboard"] {
            let mask = BinaryMask::new(width, height, make_mask(width, height, pattern))?;
            let mut elapsed = Vec::with_capacity(samples);
            let mut checksum = 0.0;
            for _ in 0..samples {
                let start = Instant::now();
                let distances = distance_transform(&mask, [0.5, 0.75])?;
                elapsed.push(start.elapsed());
                checksum = distances
                    .values()
                    .iter()
                    .step_by((distances.values().len() / 1024).max(1))
                    .sum();
            }
            elapsed.sort_unstable();
            let median = elapsed[elapsed.len() / 2];
            println!(
                "{pattern:12} {width:4}x{height:<4} median={:>9.3} ms samples={samples} checksum={checksum:.3}",
                median.as_secs_f64() * 1000.0
            );
        }
    }
    Ok(())
}

fn make_mask(width: u32, height: u32, pattern: &str) -> Vec<u8> {
    let mut mask = vec![1; (width * height) as usize];
    match pattern {
        "single_seed" => {
            mask[((height / 2) * width + width / 2) as usize] = 0;
        }
        "sparse_grid" => {
            for y in (0..height).step_by(64) {
                for x in (0..width).step_by(64) {
                    mask[(y * width + x) as usize] = 0;
                }
            }
        }
        "checkerboard" => {
            for y in 0..height {
                for x in 0..width {
                    if (x + y).is_multiple_of(2) {
                        mask[(y * width + x) as usize] = 0;
                    }
                }
            }
        }
        _ => unreachable!("benchmark pattern is known"),
    }
    mask
}
