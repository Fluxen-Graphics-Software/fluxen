use motionforge_core::{PhysicalCalibration, Unit};
use motionforge_science::{
    BinaryMask, Connectivity, LabelImage, RegionTable,
    metrics::{MetricConfig, MetricError, boundary_f1, dice, evaluate, hausdorff, iou},
    registration::{
        RegistrationConfig, RegistrationError, RegistrationSpace, ScalarImage2d,
        register_translation,
    },
    tracking::{AssociationPolicy, TrackingConfig, TrackingError, track_frames},
    volume::{VolumeConnectivity, VolumeMask, VolumeRegionTable, connected_components_3d},
};

fn mask(width: u32, height: u32, points: &[(u32, u32)]) -> BinaryMask {
    let mut values = vec![0; (width * height) as usize];
    for &(x, y) in points {
        values[(y * width + x) as usize] = 1;
    }
    BinaryMask::new(width, height, values).unwrap()
}

#[test]
fn metrics_define_empty_masks_and_physical_boundary_tolerance() {
    let empty = mask(5, 1, &[]);
    let reference = mask(5, 1, &[(1, 0)]);
    let prediction = mask(5, 1, &[(2, 0)]);
    let tight = MetricConfig::new([2.0, 1.0], 1.99).unwrap();
    let inclusive = MetricConfig::new([2.0, 1.0], 2.0).unwrap();

    assert_eq!(dice(&empty, &empty).unwrap(), 1.0);
    assert_eq!(iou(&empty, &empty).unwrap(), 1.0);
    assert_eq!(boundary_f1(&empty, &empty, inclusive).unwrap(), 1.0);
    assert_eq!(hausdorff(&empty, &empty, inclusive).unwrap().symmetric, 0.0);
    assert_eq!(dice(&reference, &empty).unwrap(), 0.0);
    assert_eq!(iou(&reference, &empty).unwrap(), 0.0);
    assert_eq!(boundary_f1(&reference, &prediction, tight).unwrap(), 0.0);
    assert_eq!(
        boundary_f1(&reference, &prediction, inclusive).unwrap(),
        1.0
    );
    assert!(
        hausdorff(&reference, &empty, inclusive)
            .unwrap()
            .symmetric
            .is_infinite()
    );
}

#[test]
fn metric_distances_match_brute_force_on_deterministic_masks() {
    let empty_1x1 = mask(1, 1, &[]);
    let full_1x1 = mask(1, 1, &[(0, 0)]);
    let full_3x3 = BinaryMask::new(3, 3, vec![1; 9]).unwrap();
    let center_3x3 = mask(3, 3, &[(1, 1)]);
    let checker_7x5 = BinaryMask::new(
        7,
        5,
        (0..5)
            .flat_map(|y| (0..7).map(move |x| u8::from((x + y) % 2 == 0)))
            .collect(),
    )
    .unwrap();
    let sparse_7x5 = deterministic_mask(7, 5, 0x1a2b_3c4d, 17);
    let moderate_31x17 = deterministic_mask(31, 17, 0xfeed_beef, 3);
    let dense_31x17 = deterministic_mask(31, 17, 0x1234_5678, 7);

    assert_eq!(reference_boundary_points(&full_3x3).len(), 8);

    for (reference, prediction, spacing, tolerance) in [
        (&empty_1x1, &empty_1x1, [1.0, 1.0], 0.0),
        (&empty_1x1, &full_1x1, [1.0, 1.0], 0.0),
        (&full_1x1, &full_1x1, [1e-200, 1e200], 1e-200),
        (&full_3x3, &center_3x3, [0.5, 2.0], 1.25),
        (&checker_7x5, &sparse_7x5, [0.5, 2.0], 2.5),
        (&moderate_31x17, &dense_31x17, [1.25, 0.75], 3.0),
    ] {
        let config = MetricConfig::new(spacing, tolerance).unwrap();
        assert_metrics_match_brute_force(reference, prediction, config);
    }
}

#[test]
fn boundary_f1_preserves_inclusive_exact_and_adjacent_tolerances() {
    let reference = mask(7, 7, &[(2, 2)]);
    let prediction = mask(7, 7, &[(3, 3)]);
    let spacing = [0.5, 2.0];
    let exact_distance = brute_force_distance([2, 2], [3, 3], spacing);

    for (tolerance, expected_score) in [
        (exact_distance.next_down(), 0.0),
        (exact_distance, 1.0),
        (exact_distance.next_up(), 1.0),
    ] {
        let config = MetricConfig::new(spacing, tolerance).unwrap();
        assert_eq!(
            boundary_f1(&reference, &prediction, config).unwrap(),
            expected_score,
            "inclusive threshold mismatch at tolerance={tolerance:?}"
        );
        assert_metrics_match_brute_force(&reference, &prediction, config);
    }
}

#[test]
fn boundary_f1_preserves_robust_hypot_rounding_at_inclusive_threshold() {
    let spacing = [0.5, 2.0];
    for (reference_point, prediction_point) in [([2, 2], [3, 3]), ([2, 2], [3, 5])] {
        let reference = mask(9, 9, &[(reference_point[0], reference_point[1])]);
        let prediction = mask(9, 9, &[(prediction_point[0], prediction_point[1])]);
        let exact_distance = brute_force_distance(reference_point, prediction_point, spacing);

        for (tolerance, expected_score) in [
            (exact_distance.next_down(), 0.0),
            (exact_distance, 1.0),
            (exact_distance.next_up(), 1.0),
        ] {
            let config = MetricConfig::new(spacing, tolerance).unwrap();
            assert_eq!(
                boundary_f1(&reference, &prediction, config).unwrap(),
                expected_score,
                "inclusive robust-hypot threshold mismatch for {reference_point:?} -> {prediction_point:?} at tolerance={tolerance:?}"
            );
            assert_metrics_match_brute_force(&reference, &prediction, config);
        }
    }
}

#[test]
fn boundary_f1_uses_robust_norm_for_subnormal_and_overflowing_squares() {
    let reference = mask(3, 1, &[(0, 0)]);
    let prediction = mask(3, 1, &[(1, 0)]);

    for spacing in [[1e-160, 1.0], [1e200, 1.0]] {
        let exact_distance = brute_force_distance([0, 0], [1, 0], spacing);
        let squared_distance = exact_distance * exact_distance;
        assert!(
            squared_distance < f64::MIN_POSITIVE || !squared_distance.is_finite(),
            "fixture must exercise a subnormal or overflowing square: {squared_distance:?}"
        );

        for (tolerance, expected_score) in [
            (exact_distance.next_down(), 0.0),
            (exact_distance, 1.0),
            (exact_distance.next_up(), 1.0),
        ] {
            let config = MetricConfig::new(spacing, tolerance).unwrap();
            assert_eq!(
                boundary_f1(&reference, &prediction, config).unwrap(),
                expected_score,
                "extreme norm threshold mismatch for spacing={spacing:?}, tolerance={tolerance:?}"
            );
            assert_metrics_match_brute_force(&reference, &prediction, config);
        }
    }
}

#[test]
fn boundary_f1_matches_brute_force_for_dense_border_and_sparse_masks() {
    let dense_reference = deterministic_mask(43, 31, 0x1357_9bdf, 2);
    let dense_prediction = deterministic_mask(43, 31, 0x2468_ace0, 2);
    let border_reference = mask(
        23,
        13,
        &[
            (0, 0),
            (0, 1),
            (0, 2),
            (1, 2),
            (2, 2),
            (22, 4),
            (22, 5),
            (21, 5),
        ],
    );
    let border_prediction = mask(
        23,
        13,
        &[
            (0, 0),
            (0, 1),
            (1, 2),
            (2, 2),
            (22, 4),
            (22, 5),
            (21, 5),
            (20, 5),
        ],
    );
    let sparse_reference = deterministic_mask(31, 17, 0x0bad_f00d, 37);
    let sparse_prediction = deterministic_mask(31, 17, 0xc001_d00d, 29);

    for (reference, prediction) in [
        (&dense_reference, &dense_prediction),
        (&border_reference, &border_prediction),
        (&sparse_reference, &sparse_prediction),
    ] {
        assert!(reference_boundary_points(reference).len() < 1_500);
        assert!(reference_boundary_points(prediction).len() < 1_500);
    }

    for (reference, prediction, spacing, tolerance) in [
        (&dense_reference, &dense_prediction, [0.5, 2.0], 0.0),
        (&dense_reference, &dense_prediction, [0.5, 2.0], 3.25),
        (&dense_reference, &dense_prediction, [0.5, 2.0], 1e6),
        (&border_reference, &border_prediction, [3.0, 0.25], 0.75),
        (&border_reference, &border_prediction, [3.0, 0.25], 1e6),
        (
            &sparse_reference,
            &sparse_prediction,
            [1e-200, 1e200],
            1e-200,
        ),
        (
            &sparse_reference,
            &sparse_prediction,
            [1e-200, 1e200],
            1e300,
        ),
    ] {
        let config = MetricConfig::new(spacing, tolerance).unwrap();
        assert_metrics_match_brute_force(reference, prediction, config);
    }
}

#[test]
fn boundary_f1_matches_brute_force_at_exact_and_adjacent_anisotropic_thresholds() {
    let reference = mask(9, 9, &[(3, 3)]);
    let prediction = mask(9, 9, &[(4, 4)]);
    for spacing in [[0.5, 2.0], [1e-200, 1e200], [1e200, 1e-200]] {
        let exact_distance = brute_force_distance([3, 3], [4, 4], spacing);
        for (tolerance, expected_score) in [
            (exact_distance.next_down(), 0.0),
            (exact_distance, 1.0),
            (exact_distance.next_up(), 1.0),
        ] {
            let config = MetricConfig::new(spacing, tolerance).unwrap();
            assert_eq!(
                boundary_f1(&reference, &prediction, config).unwrap(),
                expected_score,
                "spacing={spacing:?} tolerance={tolerance:?}"
            );
            assert_metrics_match_brute_force(&reference, &prediction, config);
        }
    }
}

#[test]
fn boundary_f1_matches_brute_force_for_radius_rounding_overflow_and_edges() {
    let just_below_integer_reference = mask(48, 3, &[(1, 1)]);
    let just_below_integer_prediction = mask(48, 3, &[(44, 1)]);
    let quotient_spacing = 0.1;
    let quotient_tolerance = 4.3;
    assert!(quotient_tolerance / quotient_spacing < 43.0);
    assert!(43.0 * quotient_spacing <= quotient_tolerance);
    let quotient_config = MetricConfig::new([quotient_spacing, 1.0], quotient_tolerance).unwrap();
    assert_eq!(
        boundary_f1(
            &just_below_integer_reference,
            &just_below_integer_prediction,
            quotient_config,
        )
        .unwrap(),
        1.0,
        "the conservatively bounded radius must include the exact matching pixel"
    );
    assert_metrics_match_brute_force(
        &just_below_integer_reference,
        &just_below_integer_prediction,
        quotient_config,
    );

    let tiny_spacing_reference = mask(7, 5, &[(0, 0), (6, 4)]);
    let tiny_spacing_prediction = mask(7, 5, &[(6, 0), (0, 4)]);
    let overflowing_quotient_config = MetricConfig::new([1e-320, 1e-320], 1.0).unwrap();
    assert!(
        (overflowing_quotient_config.boundary_tolerance()
            / overflowing_quotient_config.spacing()[0])
            .is_infinite()
    );
    assert_metrics_match_brute_force(
        &tiny_spacing_reference,
        &tiny_spacing_prediction,
        overflowing_quotient_config,
    );

    let singleton = mask(1, 1, &[(0, 0)]);
    let singleton_config = MetricConfig::new([4.0, 0.25], 0.0).unwrap();
    assert_eq!(
        boundary_f1(&singleton, &singleton, singleton_config).unwrap(),
        1.0
    );
    assert_metrics_match_brute_force(&singleton, &singleton, singleton_config);

    let four_edges_reference = mask(7, 5, &[(3, 0), (6, 2), (3, 4), (0, 2)]);
    let four_edges_prediction = mask(7, 5, &[(2, 0), (6, 3), (4, 4), (0, 1)]);
    assert_eq!(
        reference_boundary_points(&four_edges_reference).len(),
        4,
        "fixture must place a boundary point on each image edge"
    );
    for (spacing, tolerance, expected) in [([2.0, 3.0], 0.0, 0.0), ([2.0, 3.0], 1e6, 1.0)] {
        let config = MetricConfig::new(spacing, tolerance).unwrap();
        assert_eq!(
            boundary_f1(&four_edges_reference, &four_edges_prediction, config).unwrap(),
            expected,
            "spacing={spacing:?} tolerance={tolerance:?}"
        );
        assert_metrics_match_brute_force(&four_edges_reference, &four_edges_prediction, config);
    }
}

#[test]
fn boundary_f1_only_shortcuts_at_or_above_the_image_diagonal() {
    let reference = mask(5, 3, &[(0, 0)]);
    let prediction = mask(5, 3, &[(4, 2)]);
    let spacing = [0.5, 2.0];
    let exact_diagonal = brute_force_distance([0, 0], [4, 2], spacing);

    for (tolerance, expected) in [
        (exact_diagonal.next_down(), 0.0),
        (exact_diagonal, 1.0),
        (exact_diagonal.next_up(), 1.0),
    ] {
        let config = MetricConfig::new(spacing, tolerance).unwrap();
        assert_eq!(
            boundary_f1(&reference, &prediction, config).unwrap(),
            expected,
            "tolerance={tolerance:?} diagonal={exact_diagonal:?}"
        );
        assert_metrics_match_brute_force(&reference, &prediction, config);
    }
}

#[test]
fn extreme_anisotropy_metric_distances_match_brute_force() {
    let reference = mask(3, 1, &[(0, 0)]);
    let prediction = mask(3, 1, &[(1, 0)]);
    let spacing = [1e-200, 1e200];
    let config = MetricConfig::new(spacing, 1e-200).unwrap();

    assert_eq!(brute_force_distance([0, 0], [1, 0], spacing), 1e-200);
    assert_metrics_match_brute_force(&reference, &prediction, config);
}

fn assert_metrics_match_brute_force(
    reference: &BinaryMask,
    prediction: &BinaryMask,
    config: MetricConfig,
) {
    let expected_dice = brute_force_dice(reference, prediction);
    let expected_iou = brute_force_iou(reference, prediction);
    let expected_boundary_f1 = brute_force_boundary_f1(reference, prediction, config);
    let (expected_reference_to_prediction, expected_prediction_to_reference) =
        brute_force_hausdorff(reference, prediction, config.spacing());
    let actual = evaluate(reference, prediction, config).unwrap();

    assert_eq!(actual.dice, expected_dice);
    assert_eq!(actual.iou, expected_iou);
    assert_eq!(actual.boundary_f1, expected_boundary_f1);
    assert_metric_distance_close(
        actual.hausdorff.reference_to_prediction,
        expected_reference_to_prediction,
        "reference to prediction",
    );
    assert_metric_distance_close(
        actual.hausdorff.prediction_to_reference,
        expected_prediction_to_reference,
        "prediction to reference",
    );
    assert_metric_distance_close(
        actual.hausdorff.symmetric,
        expected_reference_to_prediction.max(expected_prediction_to_reference),
        "symmetric",
    );
    assert_eq!(actual.hausdorff.unit, config.unit());
    assert_eq!(actual.distance_unit, config.unit());
}

fn assert_metric_distance_close(actual: f64, expected: f64, direction: &str) {
    if expected.is_infinite() {
        assert_eq!(actual, expected, "{direction} infinite distance");
        return;
    }
    let scale = actual.abs().max(expected.abs()).max(f64::MIN_POSITIVE);
    let tolerance = scale * 1e-12 + f64::MIN_POSITIVE;
    assert!(
        (actual - expected).abs() <= tolerance,
        "{direction} distance differs: actual={actual:?}, expected={expected:?}, tolerance={tolerance:?}"
    );
}

fn brute_force_dice(reference: &BinaryMask, prediction: &BinaryMask) -> f64 {
    let mut intersection = 0_u64;
    let mut foreground_total = 0_u64;
    for (&reference, &prediction) in reference.values().iter().zip(prediction.values()) {
        intersection += u64::from(reference != 0 && prediction != 0);
        foreground_total += u64::from(reference != 0) + u64::from(prediction != 0);
    }
    if foreground_total == 0 {
        1.0
    } else {
        2.0 * intersection as f64 / foreground_total as f64
    }
}

fn brute_force_iou(reference: &BinaryMask, prediction: &BinaryMask) -> f64 {
    let mut intersection = 0_u64;
    let mut union = 0_u64;
    for (&reference, &prediction) in reference.values().iter().zip(prediction.values()) {
        intersection += u64::from(reference != 0 && prediction != 0);
        union += u64::from(reference != 0 || prediction != 0);
    }
    if union == 0 {
        1.0
    } else {
        intersection as f64 / union as f64
    }
}

fn brute_force_hausdorff(
    reference: &BinaryMask,
    prediction: &BinaryMask,
    spacing: [f64; 2],
) -> (f64, f64) {
    let reference_foreground = reference_points(reference);
    let prediction_foreground = reference_points(prediction);
    (
        brute_force_directed_distance(&reference_foreground, &prediction_foreground, spacing),
        brute_force_directed_distance(&prediction_foreground, &reference_foreground, spacing),
    )
}

fn brute_force_boundary_f1(
    reference: &BinaryMask,
    prediction: &BinaryMask,
    config: MetricConfig,
) -> f64 {
    let reference_boundary = reference_boundary_points(reference);
    let prediction_boundary = reference_boundary_points(prediction);
    match (
        reference_boundary.is_empty(),
        prediction_boundary.is_empty(),
    ) {
        (true, true) => return 1.0,
        (true, false) | (false, true) => return 0.0,
        (false, false) => {}
    }
    let spacing = config.spacing();
    let tolerance = config.boundary_tolerance();
    let recall = brute_force_fraction_within(
        &reference_boundary,
        &prediction_boundary,
        spacing,
        tolerance,
    );
    let precision = brute_force_fraction_within(
        &prediction_boundary,
        &reference_boundary,
        spacing,
        tolerance,
    );
    if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    }
}

fn brute_force_fraction_within(
    source: &[[u32; 2]],
    target: &[[u32; 2]],
    spacing: [f64; 2],
    tolerance: f64,
) -> f64 {
    let matches = source
        .iter()
        .filter(|&&point| {
            target
                .iter()
                .map(|&candidate| brute_force_distance(point, candidate, spacing))
                .fold(f64::INFINITY, f64::min)
                <= tolerance
        })
        .count();
    matches as f64 / source.len() as f64
}

fn brute_force_directed_distance(
    source: &[[u32; 2]],
    target: &[[u32; 2]],
    spacing: [f64; 2],
) -> f64 {
    if source.is_empty() {
        0.0
    } else if target.is_empty() {
        f64::INFINITY
    } else {
        source
            .iter()
            .map(|&point| {
                target
                    .iter()
                    .map(|&candidate| brute_force_distance(point, candidate, spacing))
                    .fold(f64::INFINITY, f64::min)
            })
            .fold(0.0, f64::max)
    }
}

fn brute_force_distance(first: [u32; 2], second: [u32; 2], spacing: [f64; 2]) -> f64 {
    let dx = (first[0] as f64 - second[0] as f64) * spacing[0];
    let dy = (first[1] as f64 - second[1] as f64) * spacing[1];
    dx.hypot(dy)
}

fn reference_points(mask: &BinaryMask) -> Vec<[u32; 2]> {
    mask.values()
        .iter()
        .enumerate()
        .filter_map(|(index, value)| {
            (*value != 0).then_some([index as u32 % mask.width(), index as u32 / mask.width()])
        })
        .collect()
}

fn reference_boundary_points(mask: &BinaryMask) -> Vec<[u32; 2]> {
    reference_points(mask)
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

fn deterministic_mask(width: u32, height: u32, mut state: u32, divisor: u32) -> BinaryMask {
    let values = (0..width * height)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            u8::from(state.is_multiple_of(divisor))
        })
        .collect();
    BinaryMask::new(width, height, values).unwrap()
}

#[test]
fn metric_distance_results_retain_the_configured_unit() {
    let reference = mask(3, 1, &[(0, 0)]);
    let prediction = mask(3, 1, &[(1, 0)]);
    let unlabelled_config = MetricConfig::new([0.5, 2.0], 0.5).unwrap();
    assert_eq!(unlabelled_config.unit(), Unit::Unitless);
    assert_eq!(
        hausdorff(&reference, &prediction, unlabelled_config)
            .unwrap()
            .unit,
        Unit::Unitless
    );

    let config = unlabelled_config.with_unit(Unit::Micrometer);

    assert_eq!(config.unit(), Unit::Micrometer);
    let distance = hausdorff(&reference, &prediction, config).unwrap();
    assert_eq!(distance.symmetric, 0.5);
    assert_eq!(distance.unit, Unit::Micrometer);
    let report = evaluate(&reference, &prediction, config).unwrap();
    assert_eq!(report.distance_unit, Unit::Micrometer);
    assert_eq!(report.dice, 0.0);
    assert_eq!(report.iou, 0.0);
}

#[test]
fn registration_returns_a_calibrated_moving_to_reference_translation() {
    let reference = ScalarImage2d::new(
        7,
        5,
        vec![
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 4.0,
            7.0, 5.0, 0.0, 0.0, 0.0, 0.0, 2.0, 6.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0,
        ],
    )
    .unwrap();
    let moving = ScalarImage2d::new(
        7,
        5,
        vec![
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0,
            4.0, 7.0, 5.0, 0.0, 0.0, 0.0, 0.0, 2.0, 6.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0,
        ],
    )
    .unwrap();
    let reference_space =
        RegistrationSpace::new([0.5, 2.0], [10.0, 20.0], Unit::Micrometer).unwrap();
    let moving_space = RegistrationSpace::new([0.5, 2.0], [12.0, 20.0], Unit::Micrometer).unwrap();
    let result = register_translation(
        &reference,
        &moving,
        reference_space,
        moving_space,
        RegistrationConfig::new([2, 1], 9).unwrap(),
    )
    .unwrap();

    assert_eq!(result.pixel_shift, [-1, 0]);
    assert_eq!(result.physical_translation, [-2.5, 0.0]);
    assert!(result.score > 0.99);
}

#[test]
fn tracking_is_deterministic_and_reports_births_links_and_deaths() {
    let first = LabelImage::new(6, 2, vec![1, 1, 0, 0, 2, 2, 1, 1, 0, 0, 2, 2]).unwrap();
    let second = LabelImage::new(6, 2, vec![0, 1, 1, 3, 0, 0, 0, 1, 1, 3, 0, 0]).unwrap();
    let first_regions = RegionTable::from_labels(&first, None);
    let second_regions = RegionTable::from_labels(&second, None);
    let frames = [(&first, &first_regions), (&second, &second_regions)];
    let table = track_frames(
        &frames,
        TrackingConfig::new(AssociationPolicy::MaximumOverlap, [1.0, 1.0])
            .unwrap()
            .with_minimum_iou(0.3)
            .unwrap(),
    )
    .unwrap();

    assert_eq!(table.observations().len(), 4);
    assert_eq!(table.links().len(), 1);
    assert_eq!(table.births().len(), 3);
    assert_eq!(table.deaths().len(), 1);
    assert_eq!(table.links()[0].track_id.get(), 1);
    assert_eq!(table.links()[0].from_region, 1);
    assert_eq!(table.links()[0].to_region, 1);
}

#[test]
fn volume_components_are_connectivity_and_spacing_aware() {
    let volume = VolumeMask::new(3, 2, 2, vec![1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0]).unwrap();
    let six = connected_components_3d(&volume, VolumeConnectivity::Six).unwrap();
    let twenty_six = connected_components_3d(&volume, VolumeConnectivity::TwentySix).unwrap();
    assert_eq!(six.labels().iter().copied().max(), Some(2));
    assert_eq!(twenty_six.labels().iter().copied().max(), Some(1));

    let calibration =
        PhysicalCalibration::new([0.5, 2.0, 3.0], [0.0; 3], Unit::Micrometer).unwrap();
    let table = VolumeRegionTable::from_labels(&six, Some(calibration));
    assert_eq!(table.records().len(), 2);
    assert_eq!(table.records()[0].physical_volume, Some(3.0));
}

#[test]
fn two_dimensional_components_remain_available_to_workflow_inputs() {
    let labels =
        motionforge_science::connected_components(&mask(2, 2, &[(0, 0)]), Connectivity::Four)
            .unwrap();
    assert_eq!(labels.labels(), &[1, 0, 0, 0]);
}

#[test]
fn workflow_configuration_rejects_invalid_physical_inputs_with_typed_errors() {
    assert_eq!(
        MetricConfig::new([0.0, 1.0], 1.0),
        Err(MetricError::InvalidSpacing)
    );
    assert_eq!(
        ScalarImage2d::new(0, 1, Vec::new()),
        Err(RegistrationError::EmptyExtent)
    );
    assert_eq!(
        TrackingConfig::new(AssociationPolicy::MaximumOverlap, [f64::NAN, 1.0]),
        Err(TrackingError::InvalidSpacing)
    );
}

#[test]
fn fill_holes_retains_border_connected_background() {
    use motionforge_science::{BinaryMask, fill_holes};
    let mask = BinaryMask::from_bools(
        5,
        5,
        vec![
            false, false, false, false, false, false, true, true, true, false, false, true, false,
            true, false, false, true, true, true, false, false, false, false, false, false,
        ],
    )
    .unwrap();
    let filled = fill_holes(&mask);
    assert!(filled.is_foreground(2, 2));
    assert!(!filled.is_foreground(0, 0));
    assert!(filled.is_foreground(1, 1));
}

#[test]
fn fill_holes_uses_four_connected_background() {
    use motionforge_science::{BinaryMask, fill_holes};
    let mask = BinaryMask::from_bools(
        3,
        3,
        vec![false, true, true, true, false, true, true, true, true],
    )
    .unwrap();
    let filled = fill_holes(&mask);
    assert!(!filled.is_foreground(0, 0));
    assert!(
        filled.is_foreground(1, 1),
        "diagonal background is not four-connected"
    );
}

#[test]
fn object_contours_trace_external_rectangle_and_reject_singleton() {
    use motionforge_science::{BinaryMask, object_contours};
    let mut values = vec![false; 49];
    for y in 1..=4 {
        for x in 1..=4 {
            values[y * 7 + x] = true;
        }
    }
    values[6 * 7 + 6] = true;
    let mask = BinaryMask::from_bools(7, 7, values).unwrap();
    let contours = object_contours(&mask).unwrap();
    assert_eq!(contours.len(), 1);
    assert_eq!(contours[0].area, 9.0);
    assert_eq!(contours[0].vertices.len(), 4);
    assert_ne!(contours[0].vertices.first(), contours[0].vertices.last());
}

#[test]
fn object_contours_ignore_holes() {
    use motionforge_science::{BinaryMask, object_contours};
    let mut values = vec![false; 49];
    for y in 1..=5 {
        for x in 1..=5 {
            values[y * 7 + x] = true;
        }
    }
    values[3 * 7 + 3] = false;
    let mask = BinaryMask::from_bools(7, 7, values).unwrap();
    let contours = object_contours(&mask).unwrap();
    assert_eq!(contours.len(), 1);
    assert_eq!(contours[0].area, 16.0);
}

#[test]
fn object_contours_ignore_components_nested_in_holes() {
    use motionforge_science::{BinaryMask, object_contours};
    let mut values = vec![false; 121];
    for y in 1..10 {
        for x in 1..10 {
            if x == 1 || x == 9 || y == 1 || y == 9 {
                values[y * 11 + x] = true;
            }
        }
    }
    for y in 4..7 {
        for x in 4..7 {
            values[y * 11 + x] = true;
        }
    }
    let mask = BinaryMask::from_bools(11, 11, values).unwrap();
    let contours = object_contours(&mask).unwrap();
    assert_eq!(
        contours.len(),
        1,
        "nested object should not be an external contour"
    );
    assert_eq!(contours[0].area, 64.0);
}

#[test]
fn object_contour_tracing_terminates_on_all_three_by_three_masks() {
    use motionforge_science::{BinaryMask, object_contours};
    for bits in 0_u32..512 {
        let values = (0..9).map(|index| bits & (1 << index) != 0).collect();
        let mask = BinaryMask::from_bools(3, 3, values).unwrap();
        assert!(
            object_contours(&mask).is_ok(),
            "contour did not close for mask {bits:09b}"
        );
    }
}

#[test]
fn contour_area_describes_the_simplified_polygon() {
    use motionforge_science::{BinaryMask, object_contours};
    for bits in 0_u32..65536 {
        let values = (0..16).map(|index| bits & (1 << index) != 0).collect();
        let mask = BinaryMask::from_bools(4, 4, values).unwrap();
        for contour in object_contours(&mask).unwrap() {
            let vertices = &contour.vertices;
            let area = vertices
                .iter()
                .zip(vertices.iter().cycle().skip(1))
                .take(vertices.len())
                .map(|(a, b)| a.x * b.y - b.x * a.y)
                .sum::<f64>()
                .abs()
                * 0.5;
            assert_eq!(
                contour.area, area,
                "area differs from exported polygon for mask {bits:016b}"
            );
        }
    }
}
