#![cfg(feature = "scientific")]

use motionforge::scientific::{
    Axis, AxisSet, AxisType, BinaryMask, Connectivity, DistanceTransformConfig, LabelImage,
    PhysicalCalibration, RegionTable, ScalarType, TensorDesc, TensorLayout, Unit,
    connected_components, distance_transform, distance_transform_with_config,
};

#[test]
fn public_facade_exposes_scientific_contracts_without_internal_crates() {
    let axes = AxisSet::new(vec![
        Axis::new(AxisType::Y, 3).unwrap(),
        Axis::new(AxisType::X, 4).unwrap(),
    ])
    .unwrap();
    let tensor = TensorDesc::new(ScalarType::U16, axes, TensorLayout::HWC).unwrap();
    assert_eq!(tensor.byte_len(), Ok(24));

    let mask = BinaryMask::new(4, 3, vec![1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 1]).unwrap();
    let labels = connected_components(&mask, Connectivity::Four).unwrap();
    assert_eq!(labels.labels(), &[1, 1, 0, 0, 1, 0, 2, 0, 0, 0, 2, 2]);
    let distance = distance_transform(&mask, [0.5, 2.0]).unwrap();
    assert_eq!(distance.width(), 4);
    assert_eq!(distance.height(), 3);
    assert_eq!(distance.spacing(), [0.5, 2.0]);
    assert_eq!(distance.values()[2], 0.0);

    let calibration =
        PhysicalCalibration::new([0.5, 2.0, 1.0], [0.0; 3], Unit::Micrometer).unwrap();
    let table = RegionTable::from_labels(&labels, Some(calibration));
    assert_eq!(table.records().len(), 2);
    assert!(table.to_csv().contains("physical_area"));
}

#[test]
fn distance_image_preserves_extent_spacing_order_and_owned_values() {
    let anisotropic_mask = BinaryMask::new(2, 1, vec![1, 0]).unwrap();
    let distance = distance_transform(&anisotropic_mask, [0.5, 2.0]).unwrap();

    assert_eq!((distance.width(), distance.height()), (2, 1));
    assert_eq!(distance.spacing(), [0.5, 2.0]);
    assert_eq!(distance.values(), &[0.5, 0.0]);

    let one_pixel_background = BinaryMask::new(1, 1, vec![0]).unwrap();
    let distance = distance_transform(&one_pixel_background, [1.0, 1.0]).unwrap();
    assert_eq!((distance.width(), distance.height()), (1, 1));
    assert_eq!(distance.values(), &[0.0]);
    assert_eq!(distance.into_values(), vec![0.0]);
}

#[test]
fn distance_image_preserves_default_and_configured_unit_without_converting_values() {
    let mask = BinaryMask::new(2, 1, vec![1, 0]).unwrap();
    let spacing = [0.5, 2.0];
    let default_distance = distance_transform(&mask, spacing).unwrap();
    let unitless_distance =
        distance_transform_with_config(&mask, DistanceTransformConfig::euclidean(spacing)).unwrap();
    let micrometer_distance = distance_transform_with_config(
        &mask,
        DistanceTransformConfig::euclidean(spacing).with_unit(Unit::Micrometer),
    )
    .unwrap();

    assert_eq!(default_distance.unit(), Unit::Unitless);
    assert_eq!(unitless_distance.unit(), Unit::Unitless);
    assert_eq!(micrometer_distance.unit(), Unit::Micrometer);
    assert_eq!(micrometer_distance.spacing(), spacing);
    assert_eq!(micrometer_distance.values(), default_distance.values());
    assert_eq!(micrometer_distance.values(), &[0.5, 0.0]);
}

#[test]
fn canonical_labels_are_stable_for_equivalent_provisional_labels() {
    let mut first = LabelImage::new(4, 1, vec![9, 9, 0, 4]).unwrap();
    let mut second = LabelImage::new(4, 1, vec![3, 3, 0, 8]).unwrap();
    first.canonicalize();
    second.canonicalize();
    assert_eq!(first.labels(), second.labels());
}
