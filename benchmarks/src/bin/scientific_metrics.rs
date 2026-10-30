use std::hint::black_box;
use std::time::{Duration, Instant};

use motionforge::scientific::{
    BinaryMask,
    metrics::{MetricConfig, boundary_f1, evaluate, hausdorff},
};

const WARMUPS: usize = 5;
const SAMPLES: usize = 25;
const UNMATCHED_SAMPLES: usize = 3;
const MAX_PAIRWISE_COMPARISONS: u128 = 20_000_000;
const MAX_UNMATCHED_BOUNDARY_COMPARISONS: u128 = 20_000_000;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for workload in workloads()? {
        let comparisons = estimated_pairwise_comparisons(&workload.reference, &workload.prediction);
        if comparisons > MAX_PAIRWISE_COMPARISONS {
            report_unmatched_metrics(&workload, comparisons)?;
            continue;
        }

        let config = MetricConfig::new([0.5, 2.0], 2.5)?;
        let expected = reference_metrics(&workload.reference, &workload.prediction, config);
        let actual = evaluate(&workload.reference, &workload.prediction, config)?;
        assert_metrics_close(expected, actual, &workload.name);

        report_metric(
            &workload,
            "hausdorff",
            comparisons,
            || reference_hausdorff(&workload.reference, &workload.prediction, config),
            || hausdorff(&workload.reference, &workload.prediction, config).unwrap(),
            |reference, current| assert_hausdorff_close(reference, current, &workload.name),
        );
        report_metric(
            &workload,
            "boundary_f1",
            comparisons,
            || reference_boundary_f1(&workload.reference, &workload.prediction, config),
            || boundary_f1(&workload.reference, &workload.prediction, config).unwrap(),
            |reference, current| assert_scalar_close(reference, current, &workload.name),
        );
        report_metric(
            &workload,
            "evaluate",
            comparisons,
            || reference_metrics(&workload.reference, &workload.prediction, config),
            || evaluate(&workload.reference, &workload.prediction, config).unwrap(),
            |reference, current| assert_metrics_close(reference, current, &workload.name),
        );
    }
    Ok(())
}

struct Workload {
    name: String,
    reference: BinaryMask,
    prediction: BinaryMask,
}

#[derive(Clone, Copy)]
struct WorkloadStats {
    width: u32,
    height: u32,
    foreground_reference: usize,
    foreground_prediction: usize,
}

fn workloads() -> Result<Vec<Workload>, Box<dyn std::error::Error>> {
    let mut cases = Vec::new();
    for size in [32, 64, 128] {
        let extent = (size, size);
        cases.push(make_workload("empty", extent, |_, _| false, |_, _| false)?);
        cases.push(make_workload(
            "singletons",
            extent,
            |x, y| x == size / 3 && y == size / 2,
            |x, y| x == size / 3 + 1 && y == size / 2 + 1,
        )?);
        cases.push(make_workload(
            "blob",
            extent,
            |x, y| inside_disk(x, y, size / 2, size / 2, size / 8),
            |x, y| inside_disk(x, y, size / 2 + 2, size / 2 + 1, size / 8),
        )?);
        cases.push(make_workload(
            "moderate-density",
            extent,
            |x, y| deterministic_bit(x, y, 0x6d2b_79f5) % 256 < 64,
            |x, y| deterministic_bit(x, y, 0xa511_e9b3) % 256 < 64,
        )?);
        cases.push(make_workload(
            "checkerboard",
            extent,
            |x, y| (x + y) % 2 == 0,
            |x, y| (x + y) % 2 != 0,
        )?);
    }
    for size in [64, 128, 256, 512] {
        let extent = (size, size);
        for (density, divisor) in [
            ("1-in-4096", 4096),
            ("1-in-1024", 1024),
            ("1-in-256", 256),
            ("1-in-64", 64),
            ("1-in-32", 32),
        ] {
            cases.push(make_workload(
                &format!("density-{density}"),
                extent,
                move |x, y| deterministic_bit(x, y, 0x1234_5678).is_multiple_of(divisor),
                move |x, y| deterministic_bit(x, y, 0x8765_4321).is_multiple_of(divisor),
            )?);
        }
        cases.push(make_workload(
            "sparse-16-points",
            extent,
            |x, y| deterministic_bit(x, y, 0x1234_5678).is_multiple_of(4096),
            |x, y| deterministic_bit(x, y, 0x8765_4321).is_multiple_of(4096),
        )?);
        cases.push(make_workload(
            "blob",
            extent,
            move |x, y| inside_disk(x, y, size / 2, size / 2, size / 16),
            move |x, y| inside_disk(x, y, size / 2 + 2, size / 2 + 1, size / 16),
        )?);
        cases.push(make_workload(
            "dense-50-percent",
            extent,
            |x, y| deterministic_bit(x, y, 0x3141_5926).is_multiple_of(2),
            |x, y| deterministic_bit(x, y, 0x2718_2818).is_multiple_of(2),
        )?);
    }
    Ok(cases)
}

fn make_workload(
    name: &str,
    (width, height): (u32, u32),
    reference_foreground: impl Fn(u32, u32) -> bool,
    prediction_foreground: impl Fn(u32, u32) -> bool,
) -> Result<Workload, Box<dyn std::error::Error>> {
    let mut reference = Vec::with_capacity((width * height) as usize);
    let mut prediction = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            reference.push(u8::from(reference_foreground(x, y)));
            prediction.push(u8::from(prediction_foreground(x, y)));
        }
    }
    Ok(Workload {
        name: format!("{name}-{width}x{height}"),
        reference: BinaryMask::new(width, height, reference)?,
        prediction: BinaryMask::new(width, height, prediction)?,
    })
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

fn report_metric<T: Copy>(
    workload: &Workload,
    metric: &str,
    comparisons: u128,
    mut reference: impl FnMut() -> T,
    mut current: impl FnMut() -> T,
    validate: impl Fn(T, T),
) {
    let expected = reference();
    let actual = current();
    validate(expected, actual);
    let (reference_samples, current_samples) = measure_pair(&mut reference, &mut current);
    println!(
        "benchmark=scientific_metrics metric={metric} case={case} width={width} height={height} foreground_reference={foreground_reference} foreground_prediction={foreground_prediction} pairwise_comparisons={comparisons} reference_status=measured warmups={WARMUPS} samples={SAMPLES} reference_median_ms={reference_median_ms:.6} reference_p95_ms={reference_p95_ms:.6} reference_raw_ms={reference_raw_ms} motionforge_median_ms={motionforge_median_ms:.6} motionforge_p95_ms={motionforge_p95_ms:.6} motionforge_raw_ms={motionforge_raw_ms}",
        case = workload.name,
        width = workload.reference.width(),
        height = workload.reference.height(),
        foreground_reference = foreground_count(&workload.reference),
        foreground_prediction = foreground_count(&workload.prediction),
        comparisons = comparisons,
        reference_median_ms = percentile_ms(&reference_samples, 50),
        reference_p95_ms = percentile_ms(&reference_samples, 95),
        reference_raw_ms = raw_ms(&reference_samples),
        motionforge_median_ms = percentile_ms(&current_samples, 50),
        motionforge_p95_ms = percentile_ms(&current_samples, 95),
        motionforge_raw_ms = raw_ms(&current_samples),
    );
}

fn report_unmatched_metrics(
    workload: &Workload,
    comparisons: u128,
) -> Result<(), Box<dyn std::error::Error>> {
    let config = MetricConfig::new([0.5, 2.0], 2.5)?;
    let hausdorff_result = hausdorff(&workload.reference, &workload.prediction, config)?;
    assert!(hausdorff_result.symmetric >= hausdorff_result.reference_to_prediction);
    assert!(hausdorff_result.symmetric >= hausdorff_result.prediction_to_reference);
    assert_eq!(hausdorff_result.unit, config.unit());

    let width = workload.reference.width();
    let height = workload.reference.height();
    let foreground_reference = foreground_count(&workload.reference);
    let foreground_prediction = foreground_count(&workload.prediction);
    let stats = WorkloadStats {
        width,
        height,
        foreground_reference,
        foreground_prediction,
    };
    report_unmatched_metric(
        workload,
        "hausdorff",
        comparisons,
        || hausdorff(&workload.reference, &workload.prediction, config).unwrap(),
        |_| {},
        stats,
    );
    let boundary_comparisons =
        estimated_boundary_comparisons(&workload.reference, &workload.prediction);
    if boundary_comparisons > MAX_UNMATCHED_BOUNDARY_COMPARISONS {
        for metric in ["boundary_f1", "evaluate"] {
            println!(
                "benchmark=scientific_metrics metric={metric} case={} width={width} height={height} foreground_reference={foreground_reference} foreground_prediction={foreground_prediction} pairwise_comparisons={comparisons} reference_status=skipped_pairwise_bound candidate_status=skipped_boundary_runtime_bound boundary_pairwise_comparisons={boundary_comparisons} maximum_boundary_pairwise_comparisons={MAX_UNMATCHED_BOUNDARY_COMPARISONS}",
                workload.name,
            );
        }
    } else {
        let boundary_result = boundary_f1(&workload.reference, &workload.prediction, config)?;
        let evaluate_result = evaluate(&workload.reference, &workload.prediction, config)?;
        assert!((0.0..=1.0).contains(&boundary_result));
        assert!((0.0..=1.0).contains(&evaluate_result.dice));
        assert!((0.0..=1.0).contains(&evaluate_result.iou));
        assert_eq!(evaluate_result.boundary_f1, boundary_result);
        assert_hausdorff_close(hausdorff_result, evaluate_result.hausdorff, &workload.name);
        assert_eq!(evaluate_result.distance_unit, config.unit());
        report_unmatched_metric(
            workload,
            "boundary_f1",
            comparisons,
            || boundary_f1(&workload.reference, &workload.prediction, config).unwrap(),
            |value| assert!((0.0..=1.0).contains(&value), "case={}", workload.name),
            stats,
        );
        report_unmatched_metric(
            workload,
            "evaluate",
            comparisons,
            || evaluate(&workload.reference, &workload.prediction, config).unwrap(),
            |value| {
                assert!((0.0..=1.0).contains(&value.dice), "case={}", workload.name);
                assert!((0.0..=1.0).contains(&value.iou), "case={}", workload.name);
                assert_eq!(value.distance_unit, config.unit(), "case={}", workload.name);
            },
            stats,
        );
    }
    Ok(())
}

fn report_unmatched_metric<T: Copy>(
    workload: &Workload,
    metric: &str,
    comparisons: u128,
    mut current: impl FnMut() -> T,
    validate: impl Fn(T),
    stats: WorkloadStats,
) {
    let WorkloadStats {
        width,
        height,
        foreground_reference,
        foreground_prediction,
    } = stats;
    let actual = current();
    validate(actual);
    let current_samples = measure_single(&mut current, UNMATCHED_SAMPLES);
    println!(
        "benchmark=scientific_metrics metric={metric} case={} width={width} height={height} foreground_reference={foreground_reference} foreground_prediction={foreground_prediction} pairwise_comparisons={comparisons} reference_status=skipped_pairwise_bound reference_max_pairwise_comparisons={MAX_PAIRWISE_COMPARISONS} warmups=0 samples={UNMATCHED_SAMPLES} motionforge_median_ms={:.6} motionforge_p95_ms={:.6} motionforge_raw_ms={}",
        workload.name,
        percentile_ms(&current_samples, 50),
        percentile_ms(&current_samples, 95),
        raw_ms(&current_samples),
    );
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

fn measure_single<T>(mut operation: impl FnMut() -> T, samples: usize) -> Vec<Duration> {
    (0..samples).map(|_| measure_one(&mut operation)).collect()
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

fn estimated_pairwise_comparisons(reference: &BinaryMask, prediction: &BinaryMask) -> u128 {
    let reference_foreground = foreground_count(reference) as u128;
    let prediction_foreground = foreground_count(prediction) as u128;
    let reference_boundary = boundary_points(reference).len() as u128;
    let prediction_boundary = boundary_points(prediction).len() as u128;
    2 * (reference_foreground * prediction_foreground + reference_boundary * prediction_boundary)
}

fn estimated_boundary_comparisons(reference: &BinaryMask, prediction: &BinaryMask) -> u128 {
    2 * boundary_points(reference).len() as u128 * boundary_points(prediction).len() as u128
}

fn foreground_count(mask: &BinaryMask) -> usize {
    mask.values().iter().filter(|&&value| value != 0).count()
}

fn foreground_points(mask: &BinaryMask) -> Vec<[u32; 2]> {
    mask.values()
        .iter()
        .enumerate()
        .filter_map(|(index, &value)| {
            (value != 0).then_some([index as u32 % mask.width(), index as u32 / mask.width()])
        })
        .collect()
}

fn boundary_points(mask: &BinaryMask) -> Vec<[u32; 2]> {
    foreground_points(mask)
        .into_iter()
        .filter(|&[x, y]| {
            x == 0
                || y == 0
                || x + 1 == mask.width()
                || y + 1 == mask.height()
                || !mask.is_foreground(x - 1, y)
                || !mask.is_foreground(x + 1, y)
                || !mask.is_foreground(x, y - 1)
                || !mask.is_foreground(x, y + 1)
        })
        .collect()
}

fn nearest_distance(point: [u32; 2], targets: &[[u32; 2]], spacing: [f64; 2]) -> f64 {
    targets
        .iter()
        .map(|&target| {
            let dx = (point[0] as f64 - target[0] as f64) * spacing[0];
            let dy = (point[1] as f64 - target[1] as f64) * spacing[1];
            dx.mul_add(dx, dy * dy).sqrt()
        })
        .fold(f64::INFINITY, f64::min)
}

fn reference_hausdorff(
    reference: &BinaryMask,
    prediction: &BinaryMask,
    config: MetricConfig,
) -> motionforge::scientific::metrics::HausdorffDistance {
    let reference_points = foreground_points(reference);
    let prediction_points = foreground_points(prediction);
    let directed =
        |source: &[[u32; 2]], target: &[[u32; 2]]| match (source.is_empty(), target.is_empty()) {
            (true, _) => 0.0,
            (false, true) => f64::INFINITY,
            (false, false) => source
                .iter()
                .map(|&point| nearest_distance(point, target, config.spacing()))
                .fold(0.0, f64::max),
        };
    let reference_to_prediction = directed(&reference_points, &prediction_points);
    let prediction_to_reference = directed(&prediction_points, &reference_points);
    motionforge::scientific::metrics::HausdorffDistance {
        reference_to_prediction,
        prediction_to_reference,
        symmetric: reference_to_prediction.max(prediction_to_reference),
        unit: config.unit(),
    }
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
        (true, true) => 1.0,
        (true, false) | (false, true) => 0.0,
        (false, false) => {
            let fraction_within = |source: &[[u32; 2]], target: &[[u32; 2]]| {
                source
                    .iter()
                    .filter(|&&point| {
                        nearest_distance(point, target, config.spacing())
                            <= config.boundary_tolerance()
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
    }
}

fn reference_metrics(
    reference: &BinaryMask,
    prediction: &BinaryMask,
    config: MetricConfig,
) -> motionforge::scientific::metrics::SegmentationMetrics {
    let intersection = reference
        .values()
        .iter()
        .zip(prediction.values())
        .filter(|(reference, prediction)| **reference != 0 && **prediction != 0)
        .count() as u64;
    let reference_count = foreground_count(reference) as u64;
    let prediction_count = foreground_count(prediction) as u64;
    let denominator = reference_count + prediction_count;
    let union = denominator - intersection;
    motionforge::scientific::metrics::SegmentationMetrics {
        dice: if denominator == 0 {
            1.0
        } else {
            2.0 * intersection as f64 / denominator as f64
        },
        iou: if union == 0 {
            1.0
        } else {
            intersection as f64 / union as f64
        },
        boundary_f1: reference_boundary_f1(reference, prediction, config),
        hausdorff: reference_hausdorff(reference, prediction, config),
        distance_unit: config.unit(),
    }
}

fn assert_scalar_close(reference: f64, actual: f64, case: &str) {
    assert!(
        (reference.is_infinite()
            && actual.is_infinite()
            && reference.is_sign_positive() == actual.is_sign_positive())
            || (reference - actual).abs() <= 1e-12,
        "case={case} reference={reference} actual={actual}"
    );
}

fn assert_hausdorff_close(
    reference: motionforge::scientific::metrics::HausdorffDistance,
    actual: motionforge::scientific::metrics::HausdorffDistance,
    case: &str,
) {
    assert_scalar_close(
        reference.reference_to_prediction,
        actual.reference_to_prediction,
        case,
    );
    assert_scalar_close(
        reference.prediction_to_reference,
        actual.prediction_to_reference,
        case,
    );
    assert_scalar_close(reference.symmetric, actual.symmetric, case);
    assert_eq!(reference.unit, actual.unit, "case={case}");
}

fn assert_metrics_close(
    reference: motionforge::scientific::metrics::SegmentationMetrics,
    actual: motionforge::scientific::metrics::SegmentationMetrics,
    case: &str,
) {
    assert_scalar_close(reference.dice, actual.dice, case);
    assert_scalar_close(reference.iou, actual.iou, case);
    assert_scalar_close(reference.boundary_f1, actual.boundary_f1, case);
    assert_hausdorff_close(reference.hausdorff, actual.hausdorff, case);
    assert_eq!(reference.distance_unit, actual.distance_unit, "case={case}");
}
