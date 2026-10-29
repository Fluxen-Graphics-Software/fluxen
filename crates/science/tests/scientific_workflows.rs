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
