#![cfg(feature = "scientific")]

use motionforge::dataset::{
    Axis, AxisSet, AxisType, ChunkShape, DatasetDesc, LabelTile, PhysicalCalibration, ScalarType,
    SpatialBounds, Unit, canonicalize_label_tiles,
};

#[test]
fn public_dataset_namespace_round_trips_scientific_metadata() {
    let axes = AxisSet::new(vec![
        Axis::new(AxisType::T, 2).unwrap(),
        Axis::new(AxisType::C, 1).unwrap(),
        Axis::new(AxisType::Z, 2).unwrap(),
        Axis::new(AxisType::Y, 4).unwrap(),
        Axis::new(AxisType::X, 6).unwrap(),
    ])
    .unwrap();
    let calibration =
        PhysicalCalibration::new([0.2, 0.3, 1.5], [10.0, 11.0, 12.0], Unit::Micrometer).unwrap();
    let dataset = DatasetDesc::new(ScalarType::U16, axes, calibration).unwrap();
    assert_eq!(dataset.shape(), [2, 1, 2, 4, 6]);
    assert_eq!(dataset.calibration(), calibration);
    assert_eq!(
        dataset
            .chunks(ChunkShape::new([1, 1, 1, 2, 3]).unwrap())
            .unwrap()
            .count(),
        16
    );
}

#[test]
fn public_dataset_namespace_stitches_labels() {
    let tiles = [
        LabelTile::new(SpatialBounds::new(0, 0, 2, 1).unwrap(), vec![4, 4]).unwrap(),
        LabelTile::new(SpatialBounds::new(2, 0, 2, 1).unwrap(), vec![8, 8]).unwrap(),
    ];
    let output = canonicalize_label_tiles(&tiles).unwrap();
    assert_eq!(output[0].labels(), &[1, 1]);
    assert_eq!(output[1].labels(), &[1, 1]);
}
