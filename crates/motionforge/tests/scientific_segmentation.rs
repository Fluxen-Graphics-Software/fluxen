#![cfg(feature = "scientific")]

use motionforge::scientific::{
    Axis, AxisSet, AxisType, BinaryMask, Connectivity, LabelImage, PhysicalCalibration,
    RegionTable, ScalarType, TensorDesc, TensorLayout, Unit, connected_components,
    distance_transform,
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
    assert_eq!(distance[2], 0.0);

    let calibration =
        PhysicalCalibration::new([0.5, 2.0, 1.0], [0.0; 3], Unit::Micrometer).unwrap();
    let table = RegionTable::from_labels(&labels, Some(calibration));
    assert_eq!(table.records().len(), 2);
    assert!(table.to_csv().contains("physical_area"));
}

#[test]
fn canonical_labels_are_stable_for_equivalent_provisional_labels() {
    let mut first = LabelImage::new(4, 1, vec![9, 9, 0, 4]).unwrap();
    let mut second = LabelImage::new(4, 1, vec![3, 3, 0, 8]).unwrap();
    first.canonicalize();
    second.canonicalize();
    assert_eq!(first.labels(), second.labels());
}
