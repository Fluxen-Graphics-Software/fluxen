use motionforge::algorithms::{
    AdaptiveThreshold, BinaryWatershedOptions, CropRect, HistogramConfig, MorphologyConfig,
    PseudocolorPalette, WatershedConnectivity, adaptive_threshold_rgba8, binary_watershed,
    crop_rgba8, grayscale_rgba8, morphological_gradient_rgba8, pseudocolor_rgba8,
};

#[test]
fn classic_gray_geometry_and_morphology_are_available_through_the_facade() {
    let input = [0, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255];
    let gray = grayscale_rgba8(&input, 2, 2).unwrap();
    assert_eq!(gray.len(), input.len());
    assert_eq!(gray[3], 255);

    let cropped = crop_rgba8(&input, 2, 2, CropRect::new(0, 0, 1, 1)).unwrap();
    assert_eq!(cropped.pixels, vec![0, 0, 0, 255]);

    let mask = adaptive_threshold_rgba8(
        &input,
        2,
        2,
        AdaptiveThreshold::new(1, 0, motionforge::BorderPolicy::Clamp).unwrap(),
    )
    .unwrap();
    let morphology = MorphologyConfig::from(motionforge::GrayscaleMorphologyConfig::new(
        motionforge::MorphologyRadius::square(1).unwrap(),
    ));
    let gradient = morphological_gradient_rgba8(&mask, 2, 2, morphology).unwrap();
    assert_eq!(gradient.len(), input.len());

    let mapped = pseudocolor_rgba8(&gray, 2, 2, PseudocolorPalette::Viridis).unwrap();
    assert!(
        mapped
            .as_chunks::<4>()
            .0
            .iter()
            .any(|pixel| pixel[0] != pixel[1])
    );
}

#[test]
fn classic_statistics_and_watershed_are_available_through_the_facade() {
    let input = [0, 0, 0, 255, 128, 128, 128, 255, 255, 255, 255, 255];
    let histogram = motionforge::algorithms::brightness_histogram_rgba8(
        &input,
        3,
        1,
        HistogramConfig::new(
            3,
            motionforge::HistogramDomain::Encoded,
            motionforge::HistogramRange::normalized(),
            motionforge::HistogramAlphaPolicy::IncludeAll,
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(histogram.observed_samples(), 3);

    let watershed = binary_watershed(
        &[255, 255, 255, 255, 255, 255, 255, 255, 255],
        &[1, 0, 0, 0, 0, 0, 0, 0, 2],
        3,
        3,
        BinaryWatershedOptions::new(64, WatershedConnectivity::Four).unwrap(),
    )
    .unwrap();
    assert_eq!(watershed.labels.len(), 9);
    assert!(
        watershed
            .labels
            .iter()
            .any(|label| matches!(label, motionforge::BinaryWatershedLabel::Boundary))
    );
}
