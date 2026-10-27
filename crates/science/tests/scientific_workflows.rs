use motionforge_core::{PhysicalCalibration, Unit};
use motionforge_science::{
    BinaryMask, Connectivity, LabelImage, RegionTable,
    metrics::{MetricConfig, MetricError, boundary_f1, dice, hausdorff, iou},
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
