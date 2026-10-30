use std::hint::black_box;
use std::mem::size_of;
use std::time::{Duration, Instant};

use motionforge::algorithms::{DenseMotionVector, dense_optical_flow_rgba8};

const WARMUPS: usize = 1;
const SAMPLES: usize = 5;
const MAX_REFERENCE_OPERATIONS: u128 = 50_000_000;
const FLOW_ABSOLUTE_TOLERANCE: f32 = 5.0e-4;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for (width, height, radius) in [
        (320, 240, 1),
        (320, 240, 2),
        (320, 240, 3),
        (320, 240, 4),
        (320, 240, 5),
        (320, 240, 9),
        (640, 360, 1),
        (640, 360, 2),
        (640, 360, 3),
        (640, 360, 4),
        (640, 360, 5),
    ] {
        let (reference, current) = fixture(width, height);
        let pixels = width as usize * height as usize;
        let operations = estimate_reference_operations(width, height, radius);
        if operations > MAX_REFERENCE_OPERATIONS {
            println!(
                "benchmark=dense_optical_flow case={width}x{height}-r{radius} status=skipped reason=reference-operation-guard estimated_reference_operations={operations} guard={MAX_REFERENCE_OPERATIONS}"
            );
            continue;
        }

        let expected = direct_reference(&reference, &current, width, height, radius);
        let actual = dense_optical_flow_rgba8(&reference, &current, width, height, radius)?;
        let verification = verify_field(actual.values(), &expected, width, height, radius)?;

        let current_samples = measure(|| {
            black_box(
                dense_optical_flow_rgba8(
                    black_box(&reference),
                    black_box(&current),
                    width,
                    height,
                    radius,
                )
                .expect("valid benchmark flow fixture"),
            );
        });
        let reference_samples = measure(|| {
            black_box(direct_reference(
                black_box(&reference),
                black_box(&current),
                width,
                height,
                radius,
            ));
        });

        let input_bytes = reference.len() + current.len();
        let luminance_bytes = pixels * size_of::<f32>() * 2;
        let field_bytes = pixels * size_of::<DenseMotionVector>();
        let ring_scratch_bytes = if radius >= 5 {
            width as usize * (2 * radius as usize + 2) * size_of::<[f32; 6]>()
        } else {
            0
        };
        println!(
            "benchmark=dense_optical_flow case={width}x{height}-r{radius} status=verified verification=field-tolerance absolute_tolerance={FLOW_ABSOLUTE_TOLERANCE} relative_tolerance={FLOW_ABSOLUTE_TOLERANCE} max_dx_error={:.8} max_dy_error={:.8} max_confidence_error={:.8} p95_component_error={:.8} singular_class_mismatches={} direct_singular_pixels={} estimated_reference_operations={operations} warmups={WARMUPS} samples={SAMPLES} input_fixture_bytes={input_bytes} call_luminance_bytes={luminance_bytes} call_output_field_bytes={field_bytes} call_ring_scratch_bytes={ring_scratch_bytes} call_pixel_allocation_bytes={} current_median_ms={:.3} current_p95_ms={:.3} current_raw_ms={} reference_median_ms={:.3} reference_p95_ms={:.3} reference_raw_ms={}",
            verification.max_dx_error,
            verification.max_dy_error,
            verification.max_confidence_error,
            verification.p95_component_error,
            verification.singular_class_mismatches,
            verification.direct_singular_pixels,
            luminance_bytes + field_bytes + ring_scratch_bytes,
            percentile_ms(&current_samples, 50),
            percentile_ms(&current_samples, 95),
            raw_ms(&current_samples),
            percentile_ms(&reference_samples, 50),
            percentile_ms(&reference_samples, 95),
            raw_ms(&reference_samples),
        );
    }
    Ok(())
}

fn fixture(width: u32, height: u32) -> (Vec<u8>, Vec<u8>) {
    let mut reference = Vec::with_capacity(width as usize * height as usize * 4);
    for y in 0..height {
        for x in 0..width {
            let value = texture_value(x, y);
            reference.extend_from_slice(&[value, value, value, 255]);
        }
    }
    let mut current = Vec::with_capacity(reference.len());
    for y in 0..height {
        for x in 0..width {
            let source_x = (x + width - 1) % width;
            let value = texture_value(source_x, y);
            current.extend_from_slice(&[value, value, value, 255]);
        }
    }
    (reference, current)
}

fn texture_value(x: u32, y: u32) -> u8 {
    ((x.wrapping_mul(19) + y.wrapping_mul(37) + (x.wrapping_mul(y) % 251)) % 251) as u8
}

fn estimate_reference_operations(width: u32, height: u32, radius: u32) -> u128 {
    let border = radius.saturating_add(1);
    let valid_width = width.saturating_sub(border.saturating_mul(2)) as u128;
    let valid_height = height.saturating_sub(border.saturating_mul(2)) as u128;
    let window = radius as u128 * 2 + 1;
    valid_width * valid_height * window * window
}

fn direct_reference(
    reference_rgba: &[u8],
    current_rgba: &[u8],
    width: u32,
    height: u32,
    radius: u32,
) -> Vec<DenseMotionVector> {
    let reference = luma(reference_rgba);
    let current = luma(current_rgba);
    let mut flow = vec![DenseMotionVector::default(); width as usize * height as usize];
    let radius = radius as i32;
    let border = radius + 1;
    for y in border..height as i32 - border {
        for x in border..width as i32 - border {
            let mut xx = 0.0_f32;
            let mut xy = 0.0_f32;
            let mut yy = 0.0_f32;
            let mut xt = 0.0_f32;
            let mut yt = 0.0_f32;
            let mut gradient_energy = 0.0_f32;
            for wy in -radius..=radius {
                for wx in -radius..=radius {
                    let sample_x = x + wx;
                    let sample_y = y + wy;
                    let center = (sample_y as usize * width as usize) + sample_x as usize;
                    let ix = (reference[center + 1] - reference[center - 1]) * 0.5;
                    let iy = (reference[center + width as usize]
                        - reference[center - width as usize])
                        * 0.5;
                    let it = current[center] - reference[center];
                    xx += ix * ix;
                    xy += ix * iy;
                    yy += iy * iy;
                    xt += ix * it;
                    yt += iy * it;
                    gradient_energy += ix * ix + iy * iy;
                }
            }
            let determinant = xx * yy - xy * xy;
            if determinant <= 1.0e-6 {
                continue;
            }
            let dx = (xy * yt - yy * xt) / determinant;
            let dy = (xy * xt - xx * yt) / determinant;
            let confidence =
                (determinant / (gradient_energy * gradient_energy + 1.0e-6)).clamp(0.0, 1.0);
            flow[y as usize * width as usize + x as usize] =
                DenseMotionVector { dx, dy, confidence };
        }
    }
    flow
}

fn luma(pixels: &[u8]) -> Vec<f32> {
    pixels
        .as_chunks::<4>()
        .0
        .iter()
        .map(|pixel| 0.299 * pixel[0] as f32 + 0.587 * pixel[1] as f32 + 0.114 * pixel[2] as f32)
        .collect()
}

fn verify_field(
    actual: &[DenseMotionVector],
    expected: &[DenseMotionVector],
    width: u32,
    height: u32,
    radius: u32,
) -> Result<VerificationSummary, Box<dyn std::error::Error>> {
    assert_eq!(actual.len(), expected.len());
    let border = radius + 1;
    let mut component_errors = Vec::with_capacity(actual.len() * 3);
    let mut max_dx_error = 0.0_f32;
    let mut max_dy_error = 0.0_f32;
    let mut max_confidence_error = 0.0_f32;
    let mut singular_class_mismatches = 0_usize;
    let mut direct_singular_pixels = 0_usize;
    for y in 0..height {
        for x in 0..width {
            let index = (y * width + x) as usize;
            let actual = actual[index];
            let expected = expected[index];
            let is_border = x < border || y < border || x + border >= width || y + border >= height;
            if is_border {
                assert_eq!(actual, DenseMotionVector::default(), "border ({x},{y})");
                continue;
            }
            direct_singular_pixels += usize::from(expected.confidence == 0.0);
            singular_class_mismatches +=
                usize::from((actual.confidence == 0.0) != (expected.confidence == 0.0));
            for (component, actual, expected) in [
                ("dx", actual.dx, expected.dx),
                ("dy", actual.dy, expected.dy),
                ("confidence", actual.confidence, expected.confidence),
            ] {
                let error = (actual - expected).abs();
                component_errors.push(error);
                let max_error = match component {
                    "dx" => &mut max_dx_error,
                    "dy" => &mut max_dy_error,
                    _ => &mut max_confidence_error,
                };
                *max_error = max_error.max(error);
                let tolerance = FLOW_ABSOLUTE_TOLERANCE * (1.0 + expected.abs());
                if error > tolerance {
                    return Err(format!(
                        "flow mismatch at ({x},{y}) component={component} actual={actual:?} expected={expected:?} tolerance={tolerance:?}"
                    )
                    .into());
                }
            }
        }
    }
    component_errors.sort_by(f32::total_cmp);
    let p95_index = (component_errors.len() * 95)
        .div_ceil(100)
        .saturating_sub(1);
    Ok(VerificationSummary {
        max_dx_error,
        max_dy_error,
        max_confidence_error,
        p95_component_error: component_errors[p95_index],
        singular_class_mismatches,
        direct_singular_pixels,
    })
}

struct VerificationSummary {
    max_dx_error: f32,
    max_dy_error: f32,
    max_confidence_error: f32,
    p95_component_error: f32,
    singular_class_mismatches: usize,
    direct_singular_pixels: usize,
}

fn measure(mut operation: impl FnMut()) -> Vec<Duration> {
    for _ in 0..WARMUPS {
        operation();
    }
    (0..SAMPLES)
        .map(|_| {
            let started = Instant::now();
            operation();
            started.elapsed()
        })
        .collect()
}

fn percentile_ms(samples: &[Duration], percentile: usize) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let index = (sorted.len() * percentile).div_ceil(100).saturating_sub(1);
    sorted[index].as_secs_f64() * 1_000.0
}

fn raw_ms(samples: &[Duration]) -> String {
    samples
        .iter()
        .map(|sample| format!("{:.3}", sample.as_secs_f64() * 1_000.0))
        .collect::<Vec<_>>()
        .join(",")
}
