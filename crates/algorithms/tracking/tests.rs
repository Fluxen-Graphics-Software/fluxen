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
