#![cfg(feature = "scientific")]

use motionforge::scientific::{
    BinaryMask, LabelImage, RegionTable,
    metrics::{MetricConfig, evaluate, hausdorff},
    tracking::{AssociationPolicy, TrackingConfig, track_frames},
    volume::{VolumeConnectivity, VolumeMask, connected_components_3d},
};

#[test]
fn public_facade_exposes_scientific_workflow_contracts() {
    let reference = BinaryMask::new(2, 1, vec![1, 0]).unwrap();
    let prediction = BinaryMask::new(2, 1, vec![0, 1]).unwrap();
    let config = MetricConfig::new([1.0, 1.0], 1.0).unwrap();
    let report = evaluate(&reference, &prediction, config).unwrap();
    assert_eq!(report.dice, 0.0);
    assert_eq!(
        hausdorff(&reference, &prediction, config)
            .unwrap()
            .symmetric,
        1.0
    );

    let labels = LabelImage::new(2, 1, vec![1, 0]).unwrap();
    let regions = RegionTable::from_labels(&labels, None);
    let frames = [(&labels, &regions)];
    let tracks = track_frames(
        &frames,
        TrackingConfig::new(AssociationPolicy::MaximumOverlap, [1.0, 1.0]).unwrap(),
    )
    .unwrap();
    assert_eq!(tracks.births().len(), 1);

    let volume = VolumeMask::new(1, 1, 1, vec![1]).unwrap();
    let components = connected_components_3d(&volume, VolumeConnectivity::Six).unwrap();
    assert_eq!(components.labels(), &[1]);
}
