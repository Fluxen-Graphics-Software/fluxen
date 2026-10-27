use motionforge_core::{
    Axis, AxisSet, AxisType, PhysicalCalibration, ScalarType, TensorDesc, TensorLayout, Unit,
};

#[test]
fn scientific_tensor_layout_and_calibration_are_explicit() {
    let axes = AxisSet::new(vec![
        Axis::new(AxisType::Y, 13).unwrap(),
        Axis::new(AxisType::X, 17).unwrap(),
    ])
    .unwrap();
    let tensor = TensorDesc::new(ScalarType::U16, axes, TensorLayout::HWC).unwrap();
    assert_eq!(tensor.byte_len(), Ok(13 * 17 * 2));
    let calibration =
        PhysicalCalibration::new([0.5, 0.75, 1.0], [0.0; 3], Unit::Micrometer).unwrap();
    assert_eq!(calibration.spacing[1], 0.75);
}

#[test]
fn scientific_descriptors_reject_duplicate_axes_and_bad_spacing() {
    assert!(
        AxisSet::new(vec![
            Axis::new(AxisType::X, 2).unwrap(),
            Axis::new(AxisType::X, 2).unwrap()
        ])
        .is_err()
    );
    assert!(PhysicalCalibration::new([0.0, 1.0, 1.0], [0.0; 3], Unit::Micrometer).is_err());
}
