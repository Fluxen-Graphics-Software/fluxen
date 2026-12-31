use super::*;

const CENTER: [f32; 2] = [22.5, 18.5];
const SETTINGS: Settings = Settings {
    template_px: [15, 13],
    radius_px: 6,
    minimum_confidence: 0.85,
};

struct Image {
    width: u32,
    height: u32,
    samples: Vec<f32>,
}

impl Image {
    fn new(width: u32, height: u32, sample: impl Fn(f32, f32) -> f32) -> Self {
        let mut samples = Vec::new();
        for y in 0..height {
            for x in 0..width {
                samples.push(sample(x as f32 + 0.5, y as f32 + 0.5));
            }
        }
        Self {
            width,
            height,
            samples,
        }
    }

    fn plane(&self) -> Plane<'_> {
        Plane {
            width: self.width,
            height: self.height,
            samples: &self.samples,
        }
    }
}

// Evaluate a continuous asymmetric signal independently on both pixel grids.
fn signal(x: f32, y: f32) -> f32 {
    0.5 + 0.17 * (0.63 * x + 0.14 * y).sin()
        + 0.13 * (0.31 * x - 0.78 * y).cos()
        + 0.11 * (0.92 * x + 0.59 * y).sin()
        + 0.07 * (0.11 * x + 0.04 * x * y).cos()
}

fn plate([dx, dy]: [f32; 2]) -> Image {
    Image::new(47, 39, |x, y| signal(x - dx, y - dy))
}

fn found(result: Outcome) -> ([f32; 2], [f32; 2], f32) {
    match result {
        Outcome::Found {
            center_px,
            delta_px,
            confidence,
        } => {
            assert!((0.0..=1.0).contains(&confidence));
            (center_px, delta_px, confidence)
        }
        other => panic!("Expected an accepted point, got {other:?}"),
    }
}

#[test]
fn continuous_motion_has_small_signed_residuals() {
    let reference = plate([0., 0.]);
    for (center, delta) in [
        (CENTER, [0.5, -0.5]),
        (CENTER, [-2.375, 1.25]),
        ([21.75, 17.125], [1.625, -2.25]),
        (CENTER, [0., 0.]),
    ] {
        let current = plate(delta);
        let run = || {
            track(
                reference.plane(),
                current.plane(),
                center,
                [23.25, 17.75],
                SETTINGS,
                || false,
            )
            .unwrap()
        };
        let outcome = run();
        assert_eq!(outcome, run());
        let (position, measured, confidence) = found(outcome);
        let error = [measured[0] - delta[0], measured[1] - delta[1]];
        println!("center={center:?} delta={delta:?} residual={error:?} confidence={confidence}");
        for axis in 0..2 {
            assert_eq!(measured[axis], position[axis] - center[axis]);
            // Allow interpolation bias on independently sampled, curved signals.
            assert!(
                error[axis].abs() <= 0.08,
                "delta {delta:?}, error {error:?}"
            );
        }
        assert!(confidence > 0.98);
    }
}

#[test]
fn full_patch_can_touch_each_edge_but_cannot_extend_outside() {
    let a = Image::new(17, 13, signal);
    let b = Image::new(17, 13, |x, y| signal(x - 12., y - 8.));
    let settings = Settings {
        template_px: [5, 5],
        radius_px: 2,
        minimum_confidence: 0.99,
    };
    let run = |center, predicted| {
        track(a.plane(), b.plane(), center, predicted, settings, || false).unwrap()
    };
    let (position, delta, _) = found(run([2.5, 2.5], [12.5, 8.5]));
    assert_eq!(position, [14.5, 10.5]);
    assert_eq!(delta, [12., 8.]);
    for (center, predicted) in [
        ([2.49, 2.5], [14.5, 10.5]),
        ([2.5, 2.5], [16.51, 10.5]),
        ([2.5, 2.5], [14.5, -1.]),
    ] {
        assert_eq!(run(center, predicted), Outcome::Lost(Loss::Outside));
    }
}

#[test]
fn brightness_gain_and_offset_preserve_identity_at_the_search_limit() {
    let a = plate([0., 0.]);
    let b = Image::new(47, 39, |x, y| 0.4 * signal(x - 6., y + 3.) + 0.25);
    let result = track(a.plane(), b.plane(), CENTER, CENTER, SETTINGS, || false).unwrap();
    let (_, delta, confidence) = found(result);
    assert_eq!(delta, [6., -3.]);
    assert!(confidence > 0.99999);
}

fn marker(x: f32, y: f32) -> f32 {
    if x.abs() <= 3. && y.abs() <= 3. {
        ((x * 13. + y * 17. + x * y * 3.).rem_euclid(23.) + 1.) / 24.
    } else {
        0.
    }
}

#[test]
fn repeated_markers_are_uncertain_but_an_imperfect_distractor_loses() {
    let a = Image::new(47, 39, |x, y| marker(x - CENTER[0], y - CENTER[1]));
    let settings = Settings {
        template_px: [9, 9],
        radius_px: 9,
        ..SETTINGS
    };
    for damage in [false, true] {
        let b = Image::new(47, 39, |x, y| {
            let left = if damage && y > CENTER[1] {
                0.
            } else {
                marker(x - 15.5, y - 18.5)
            };
            left + marker(x - 29.5, y - 18.5)
        });
        let result = track(a.plane(), b.plane(), CENTER, CENTER, settings, || false).unwrap();
        if damage {
            assert_eq!(found(result).1, [7., 0.]);
        } else {
            let Outcome::Uncertain {
                candidate_px,
                confidence,
            } = result
            else {
                panic!("Duplicate markers must not generate a key: {result:?}");
            };
            assert_eq!(candidate_px, [15.5, 18.5]);
            assert_eq!(confidence, 1.);
        }
    }
}

#[test]
fn flat_patches_occlusion_and_scene_cut_never_synthesize_a_key() {
    let a = plate([0., 0.]);
    let flat = Image::new(47, 39, |_, _| 0.3);
    let cut = Image::new(47, 39, |x, y| (x * 9. + y * 11.).rem_euclid(13.) / 13.);
    let run = |a: &Image, b: &Image| {
        track(a.plane(), b.plane(), CENTER, CENTER, SETTINGS, || false).unwrap()
    };
    assert_eq!(run(&flat, &a), Outcome::Lost(Loss::Textureless));
    assert_eq!(run(&a, &flat), Outcome::Lost(Loss::Textureless));
    assert_eq!(run(&a, &cut), Outcome::Lost(Loss::LowConfidence));
}

#[test]
fn threshold_and_prediction_are_hard_bounds_even_during_refinement() {
    let a = plate([0., 0.]);
    let b = plate([1.5, -0.5]);
    let run = |radius_px, minimum_confidence| {
        let settings = Settings {
            radius_px,
            minimum_confidence,
            ..SETTINGS
        };
        track(a.plane(), b.plane(), CENTER, CENTER, settings, || false).unwrap()
    };
    let (_, delta, score) = found(run(1, 0.85));
    assert_eq!(delta[0], 1.);
    assert!(score < 0.99);
    assert_eq!(run(1, 0.99), Outcome::Lost(Loss::LowConfidence));
    assert!(found(run(2, 0.99)).2 > 0.99);
}

#[test]
fn cancellation_before_and_inside_search_is_distinct_from_loss() {
    let a = plate([0., 0.]);
    for stop in [1, 9] {
        let mut polls = 0;
        let result = track(a.plane(), a.plane(), CENTER, CENTER, SETTINGS, || {
            polls += 1;
            polls == stop
        });
        assert_eq!(result, Err(Error::Cancelled));
        assert_eq!(polls, stop);
    }
}

#[test]
fn invalid_requests_are_rejected_without_scanning_outside_the_window() {
    let mut image = plate([0., 0.]);
    image.samples[0] = f32::NAN;
    let a = image.plane();
    let run = |b, center, settings| track(a, b, center, CENTER, settings, || false);
    assert_eq!(found(run(a, CENTER, SETTINGS).unwrap()).1, [0., 0.]);
    for b in [
        Plane { width: 0, ..a },
        Plane {
            width: u32::MAX,
            ..a
        },
        Plane {
            samples: &a.samples[1..],
            ..a
        },
        Plane {
            width: 39,
            height: 47,
            ..a
        },
    ] {
        assert_eq!(run(b, CENTER, SETTINGS), Err(Error::InvalidPlane));
    }
    for (template_px, radius_px, minimum_confidence) in [
        ([1, 3], 1, 0.7),
        ([4, 3], 1, 0.7),
        ([3, 33], 1, 0.7),
        ([3, 3], 0, 0.7),
        ([3, 3], 65, 0.7),
        ([3, 3], 1, f32::NAN),
        ([3, 3], 1, 1.01),
    ] {
        let settings = Settings {
            template_px,
            radius_px,
            minimum_confidence,
        };
        assert_eq!(run(a, CENTER, settings), Err(Error::InvalidSettings));
    }
    assert_eq!(run(a, [f32::NAN, 1.], SETTINGS), Err(Error::InvalidCenter));
    let mut b = plate([0., 0.]);
    b.samples[18 * 47 + 22] = f32::INFINITY;
    assert_eq!(
        run(b.plane(), CENTER, SETTINGS),
        Err(Error::NonFiniteSample)
    );
}

#[test]
fn clipped_search_with_no_horizontal_information_is_ambiguous() {
    let image = Image::new(5, 3, |_, y| (y - 0.5) * 0.5);
    let settings = Settings {
        template_px: [3, 3],
        radius_px: 1,
        ..SETTINGS
    };
    let outcome = track(
        image.plane(),
        image.plane(),
        [1.5, 1.5],
        [2., 1.5],
        settings,
        || false,
    )
    .unwrap();
    assert!(matches!(outcome, Outcome::Uncertain { .. }), "{outcome:?}");
}

#[test]
fn smooth_single_peak_is_not_its_own_rival() {
    let image = Image::new(47, 39, |x, y| {
        let u = (x - 22.5) / 8.;
        let v = (y - 18.5) / 6.;
        (-0.5 * (u * u + v * v)).exp()
    });
    let outcome = track(
        image.plane(),
        image.plane(),
        CENTER,
        [23., 18.],
        SETTINGS,
        || false,
    )
    .unwrap();
    assert_eq!(found(outcome).1, [0., 0.]);
}

// The reference evaluates the former four-operand separable interpolation.
// Its output is built by tap index, independently of the production row gather.
fn interpolation_reference(
    plane: Plane<'_>,
    center: [f64; 2],
    size: [usize; 2],
) -> Result<(Vec<f64>, f64), Error> {
    let [left, top] = [0, 1].map(|axis| center[axis] - size[axis] as f64 / 2.);
    let [fx, fy] = [left.fract(), top.fract()];
    let stride = plane.width as usize;
    let at = |x, y| f64::from(plane.samples[y * stride + x]);
    let mut taps = (0..size[0] * size[1])
        .map(|index| {
            let x = left as usize + index % size[0];
            let y = top as usize + index / size[0];
            let u = x + usize::from(fx != 0.);
            let v = y + usize::from(fy != 0.);
            let upper = at(x, y) * (1. - fx) + at(u, y) * fx;
            let lower = at(x, v) * (1. - fx) + at(u, v) * fx;
            upper * (1. - fy) + lower * fy
        })
        .collect::<Vec<_>>();
    let sum = taps.iter().fold(0., |sum, &tap| sum + tap);
    if !sum.is_finite() {
        return Err(Error::NonFiniteSample);
    }
    let count = taps.len() as f64;
    let mean = sum / count;
    for sample in &mut taps {
        *sample -= mean;
    }
    let energy = taps.iter().fold(0., |sum, &sample| sum + sample * sample);
    let norm = if energy <= count * 1e-10 {
        0.
    } else {
        energy.sqrt()
    };
    Ok((taps, norm))
}

fn check_patch_bits(plane: Plane<'_>, center: [f64; 2], size: [usize; 2]) -> Vec<f64> {
    let mut actual = vec![f64::NAN; size[0] * size[1]];
    let result = patch(plane, center, size, &mut actual);
    match interpolation_reference(plane, center, size) {
        Err(error) => assert_eq!(result, Err(error), "center {center:?}, size {size:?}"),
        Ok((expected, norm)) => {
            assert_eq!(
                result.unwrap().to_bits(),
                norm.to_bits(),
                "norm at {center:?}"
            );
            for (index, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "tap {index} at {center:?}");
            }
        }
    }
    actual
}

fn parity_plane(samples: &[f32], width: u32, height: u32) -> Plane<'_> {
    Plane {
        width,
        height,
        samples,
    }
}

#[test]
fn integral_patch_bits_keep_signed_zero_and_sequential_cancellation() {
    let center = [1.5, 1.5];
    let size = [3, 3];
    let zeros = [-0., 0., 1., -1., 0., -0., 0., -0., 0.];
    let values = check_patch_bits(parity_plane(&zeros, 3, 3), center, size);
    assert_eq!(values[0].to_bits(), (-0_f64).to_bits());
    assert_eq!(values[1].to_bits(), 0_f64.to_bits());
    check_patch_bits(
        parity_plane(&[-0., 0., -0., 0., 0., -0., 0., -0., 0.], 3, 3),
        center,
        size,
    );

    let big = 2_f32.powi(60);
    let sensitive = [big, 0., 0., -big, 1., 0., 0., 0., 0.];
    let values = check_patch_bits(parity_plane(&sensitive, 3, 3), center, size);
    assert_eq!(values[1].to_bits(), (-1_f64 / 9.).to_bits());

    let extremes = [
        f32::MAX,
        -f32::MAX,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::from_bits(1),
        -f32::from_bits(1),
        0.,
        -0.,
        1.,
    ];
    check_patch_bits(parity_plane(&extremes, 3, 3), center, size);
}

#[test]
fn integral_and_one_axis_fractional_patches_touch_only_the_required_samples() {
    let mut samples = [f32::NAN; 6 * 5];
    for row in 2..5 {
        for col in 3..6 {
            samples[row * 6 + col] = (row * 3 + col * col) as f32;
        }
    }
    let size = [3, 3];
    let edge = [4.5, 3.5];
    check_patch_bits(parity_plane(&samples, 6, 5), edge, size);
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut poisoned = samples;
        poisoned[4 * 6 + 5] = invalid;
        let mut scratch = [0.; 9];
        assert_eq!(
            patch(parity_plane(&poisoned, 6, 5), edge, size, &mut scratch),
            Err(Error::NonFiniteSample)
        );
        check_patch_bits(parity_plane(&poisoned, 6, 5), edge, size);
    }
    for center in [[4.25, 3.5], [4.5, 3.25]] {
        let mut scratch = [0.; 9];
        assert_eq!(
            patch(parity_plane(&samples, 6, 5), center, size, &mut scratch),
            Err(Error::NonFiniteSample)
        );
    }
    for row in 2..5 {
        samples[row * 6 + 2] = (row * row + 5) as f32;
    }
    for col in 3..6 {
        samples[6 + col] = (2 * col + col * col) as f32;
    }
    // Extra poison at the unused corner distinguishes single-axis support.
    for center in [[4.25, 3.5], [4.5, 3.25], edge] {
        check_patch_bits(parity_plane(&samples, 6, 5), center, size);
    }
}

#[test]
fn one_position_search_preserves_exact_outcome_and_poll_boundary() {
    let samples = [-0., 0., 1., -1., 0.25, -0.25, 0.5, -0.5, -0.];
    let plane = Plane {
        width: 3,
        height: 3,
        samples: &samples,
    };
    let center = [1.5; 2];
    let settings = Settings {
        template_px: [3; 2],
        radius_px: 1,
        minimum_confidence: 1.,
    };
    for stop in [None, Some(1), Some(2), Some(3)] {
        let mut polls = 0;
        let result = track(plane, plane, center, center, settings, || {
            polls += 1;
            stop == Some(polls)
        });
        assert_eq!(polls, stop.unwrap_or(3));
        if stop.is_some() {
            assert_eq!(result, Err(Error::Cancelled));
        } else {
            let (actual, shift, confidence) = found(result.unwrap());
            assert_eq!(actual.map(f32::to_bits), center.map(f32::to_bits));
            assert_eq!(shift.map(f32::to_bits), [0_f32.to_bits(); 2]);
            assert_eq!(confidence.to_bits(), 1_f32.to_bits());
        }
    }
}
