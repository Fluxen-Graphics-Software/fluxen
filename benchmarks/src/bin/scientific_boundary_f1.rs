use std::hint::black_box;
use std::time::{Duration, Instant};

use motionforge::scientific::{BinaryMask, metrics::MetricConfig, metrics::boundary_f1};

const WARMUPS: usize = 1;
const SAMPLES: usize = 3;

type Workload = (String, BinaryMask, BinaryMask, f64);

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for (case, reference, prediction, tolerance) in workloads()? {
        let config = MetricConfig::new([0.5, 2.0], tolerance)?;
        let expected = reference_boundary_f1(&reference, &prediction, config);
        let actual = boundary_f1(&reference, &prediction, config)?;
        assert_eq!(actual, expected, "correctness mismatch for {case}");

        let reference_operation = || reference_boundary_f1(&reference, &prediction, config);
        let current_operation = || boundary_f1(&reference, &prediction, config).unwrap();
        let (reference_samples, current_samples) =
            measure_pair(reference_operation, current_operation);
        let reference_boundaries = boundary_points(&reference).len();
        let prediction_boundaries = boundary_points(&prediction).len();
        let pairwise_comparisons = 2 * reference_boundaries as u128 * prediction_boundaries as u128;

        println!(
            "benchmark=scientific_boundary_f1 case={case} width={} height={} tolerance={tolerance} reference_boundaries={reference_boundaries} prediction_boundaries={prediction_boundaries} pairwise_comparisons={pairwise_comparisons} warmups={WARMUPS} samples={SAMPLES} reference_median_ms={:.6} reference_p95_ms={:.6} reference_raw_ms={} motionforge_median_ms={:.6} motionforge_p95_ms={:.6} motionforge_raw_ms={}",
            reference.width(),
            reference.height(),
            percentile_ms(&reference_samples, 50),
            percentile_ms(&reference_samples, 95),
            raw_ms(&reference_samples),
            percentile_ms(&current_samples, 50),
            percentile_ms(&current_samples, 95),
            raw_ms(&current_samples),
        );
    }
    Ok(())
}

fn workloads() -> Result<Vec<Workload>, Box<dyn std::error::Error>> {
    let dense_reference = make_mask(256, 256, |x, y| {
        deterministic_bit(x, y, 0x1357_9bdf).is_multiple_of(2)
    })?;
    let dense_prediction = make_mask(256, 256, |x, y| {
        deterministic_bit(x, y, 0x2468_ace0).is_multiple_of(2)
    })?;
    let checkerboard_reference = make_mask(128, 128, |x, y| (x + y) % 2 == 0)?;
    let checkerboard_prediction = make_mask(128, 128, |x, y| (x + y) % 2 != 0)?;
    let small_dense_reference = make_mask(16, 16, |x, y| {
        deterministic_bit(x, y, 0x1020_3040).is_multiple_of(2)
    })?;
    let small_dense_prediction = make_mask(16, 16, |x, y| {
        deterministic_bit(x, y, 0x5060_7080).is_multiple_of(2)
    })?;
    let singleton_1x1_reference = make_mask(1, 1, |_, _| true)?;
    let singleton_1x1_prediction = make_mask(1, 1, |_, _| true)?;
    let sparse_reference = make_mask(256, 256, |x, y| {
        deterministic_bit(x, y, 0xdead_beef).is_multiple_of(256)
    })?;
    let sparse_prediction = make_mask(256, 256, |x, y| {
        deterministic_bit(x, y, 0xc001_d00d).is_multiple_of(256)
    })?;
    let very_sparse_reference = make_mask(256, 256, |x, y| {
        deterministic_bit(x, y, 0x1234_5678).is_multiple_of(4096)
    })?;
    let very_sparse_prediction = make_mask(256, 256, |x, y| {
        deterministic_bit(x, y, 0x8765_4321).is_multiple_of(4096)
    })?;
    let sparse_32_reference = make_mask(256, 256, |x, y| {
        deterministic_bit(x, y, 0x1234_5678).is_multiple_of(2048)
    })?;
    let sparse_32_prediction = make_mask(256, 256, |x, y| {
        deterministic_bit(x, y, 0x8765_4321).is_multiple_of(2048)
    })?;
    let sparse_64_reference = make_mask(256, 256, |x, y| {
        deterministic_bit(x, y, 0x1234_5678).is_multiple_of(1024)
    })?;
    let sparse_64_prediction = make_mask(256, 256, |x, y| {
        deterministic_bit(x, y, 0x8765_4321).is_multiple_of(1024)
    })?;
    let isolated_reference = make_mask(256, 256, |x, y| x == 16 && y == 32)?;
    let isolated_prediction = make_mask(256, 256, |x, y| x == 200 && y == 192)?;
    let compact_reference = make_mask(256, 256, |x, y| inside_disk(x, y, 120, 128, 48))?;
    let compact_prediction = make_mask(256, 256, |x, y| inside_disk(x, y, 124, 128, 48))?;

    Ok(vec![
        (
            "dense-random-256-tolerance-2.5".to_owned(),
            dense_reference.clone(),
            dense_prediction.clone(),
            2.5,
        ),
        (
            "dense-random-256-full-image-radius".to_owned(),
            dense_reference.clone(),
            dense_prediction.clone(),
            1e6,
        ),
        (
            "dense-random-256-half-image-radius".to_owned(),
            dense_reference.clone(),
            dense_prediction.clone(),
            130.0,
        ),
        (
            "dense-random-256-64-percent-radius".to_owned(),
            dense_reference.clone(),
            dense_prediction.clone(),
            160.0,
        ),
        (
            "dense-random-256-80-percent-radius".to_owned(),
            dense_reference.clone(),
            dense_prediction.clone(),
            200.0,
        ),
        (
            "dense-random-256-full-rectangle-radius".to_owned(),
            dense_reference.clone(),
            dense_prediction.clone(),
            255.0,
        ),
        (
            "dense-random-256-near-diagonal-radius".to_owned(),
            dense_reference,
            dense_prediction,
            500.0,
        ),
        (
            "checkerboard-128-tolerance-2.5".to_owned(),
            checkerboard_reference,
            checkerboard_prediction,
            2.5,
        ),
        (
            "dense-random-16-tolerance-2.5".to_owned(),
            small_dense_reference,
            small_dense_prediction,
            2.5,
        ),
        (
            "singleton-1x1-zero-tolerance".to_owned(),
            singleton_1x1_reference,
            singleton_1x1_prediction,
            0.0,
        ),
        (
            "sparse-random-256-tolerance-2.5".to_owned(),
            sparse_reference,
            sparse_prediction,
            2.5,
        ),
        (
            "very-sparse-random-256-tolerance-2.5".to_owned(),
            very_sparse_reference,
            very_sparse_prediction,
            2.5,
        ),
        (
            "sparse-32-points-256-tolerance-2.5".to_owned(),
            sparse_32_reference,
            sparse_32_prediction,
            2.5,
        ),
        (
            "sparse-64-points-256-tolerance-2.5".to_owned(),
            sparse_64_reference,
            sparse_64_prediction,
            2.5,
        ),
        (
            "singletons-256-tolerance-2.5".to_owned(),
            isolated_reference,
            isolated_prediction,
            2.5,
        ),
        (
            "compact-objects-256-tolerance-2.5".to_owned(),
            compact_reference,
            compact_prediction,
            2.5,
        ),
    ])
}

fn make_mask(
    width: u32,
    height: u32,
    foreground: impl Fn(u32, u32) -> bool,
) -> Result<BinaryMask, Box<dyn std::error::Error>> {
    let mut values = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            values.push(u8::from(foreground(x, y)));
        }
    }
    Ok(BinaryMask::new(width, height, values)?)
}

fn inside_disk(x: u32, y: u32, center_x: u32, center_y: u32, radius: u32) -> bool {
    let dx = x.abs_diff(center_x) as u64;
    let dy = y.abs_diff(center_y) as u64;
    dx * dx + dy * dy <= u64::from(radius) * u64::from(radius)
}

fn deterministic_bit(x: u32, y: u32, seed: u32) -> u32 {
    let mut value = seed ^ x.wrapping_mul(0x9e37_79b9) ^ y.wrapping_mul(0x85eb_ca6b);
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb_352d);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846c_a68b);
    value ^ (value >> 16)
}

fn boundary_points(mask: &BinaryMask) -> Vec<[u32; 2]> {
    mask.values()
        .iter()
        .enumerate()
        .filter_map(|(index, &value)| {
            if value == 0 {
                return None;
            }
            let x = index as u32 % mask.width();
            let y = index as u32 / mask.width();
            (x == 0
                || y == 0
                || x + 1 == mask.width()
                || y + 1 == mask.height()
                || !mask.is_foreground(x - 1, y)
                || !mask.is_foreground(x + 1, y)
                || !mask.is_foreground(x, y - 1)
                || !mask.is_foreground(x, y + 1))
            .then_some([x, y])
        })
        .collect()
}

fn reference_boundary_f1(
    reference: &BinaryMask,
    prediction: &BinaryMask,
    config: MetricConfig,
) -> f64 {
    let reference_boundary = boundary_points(reference);
    let prediction_boundary = boundary_points(prediction);
    match (
        reference_boundary.is_empty(),
        prediction_boundary.is_empty(),
    ) {
        (true, true) => return 1.0,
        (true, false) | (false, true) => return 0.0,
        (false, false) => {}
    }

    let fraction_within = |source: &[[u32; 2]], target: &[[u32; 2]]| {
        source
            .iter()
            .filter(|&&[x, y]| {
                let nearest = target
                    .iter()
                    .map(|&[target_x, target_y]| {
                        let dx = (x as f64 - target_x as f64) * config.spacing()[0];
                        let dy = (y as f64 - target_y as f64) * config.spacing()[1];
                        dx.mul_add(dx, dy * dy).sqrt()
                    })
                    .fold(f64::INFINITY, f64::min);
                nearest <= config.boundary_tolerance()
            })
            .count() as f64
            / source.len() as f64
    };
    let precision = fraction_within(&prediction_boundary, &reference_boundary);
    let recall = fraction_within(&reference_boundary, &prediction_boundary);
    if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    }
}

fn measure_pair<T>(
    mut reference: impl FnMut() -> T,
    mut current: impl FnMut() -> T,
) -> (Vec<Duration>, Vec<Duration>) {
    for _ in 0..WARMUPS {
        black_box(reference());
        black_box(current());
    }
    let mut reference_samples = Vec::with_capacity(SAMPLES);
    let mut current_samples = Vec::with_capacity(SAMPLES);
    for sample in 0..SAMPLES {
        if sample % 2 == 0 {
            reference_samples.push(measure_one(&mut reference));
            current_samples.push(measure_one(&mut current));
        } else {
            current_samples.push(measure_one(&mut current));
            reference_samples.push(measure_one(&mut reference));
        }
    }
    (reference_samples, current_samples)
}

fn measure_one<T>(mut operation: impl FnMut() -> T) -> Duration {
    let start = Instant::now();
    black_box(operation());
    start.elapsed()
}

fn percentile_ms(samples: &[Duration], percentile: usize) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let index = ((sorted.len() - 1) * percentile).div_ceil(100);
    sorted[index].as_secs_f64() * 1000.0
}

fn raw_ms(samples: &[Duration]) -> String {
    samples
        .iter()
        .map(|sample| format!("{:.6}", sample.as_secs_f64() * 1000.0))
        .collect::<Vec<_>>()
        .join(",")
}
