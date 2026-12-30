//! Public comparison of stored RGBA8 frames.
use fluxen::algorithms::{StatisticsError, compare_rgba8};

#[test]
fn hidden_rgb_and_alpha_contribute_to_exact_absolute_errors() {
    let a = [255, 0, 3, 0, 8, 9, 10, 255, 7, 7, 7, 7];
    let b = [0, 0, 5, 0, 8, 9, 10, 0, 7, 7, 7, 7];
    let comparison = compare_rgba8(&a, &b, 3, 1).unwrap();
    assert_eq!(comparison.difference, [255, 255, 0]);
    assert_eq!(comparison.changed_pixels, 2);
    assert_eq!(comparison.peak, 255);
    assert_eq!(comparison.absolute_sum, 512);
    assert_eq!(comparison.mean_absolute, 512. / 12.);
    assert_eq!(compare_rgba8(&b, &a, 3, 1).unwrap(), comparison);
    let same = compare_rgba8(&a, &a, 3, 1).unwrap();
    assert_eq!(same.difference, [0; 3]);
    assert_eq!(same.changed_pixels, 0);
    assert_eq!(same.mean_absolute, 0.);
}

#[test]
fn comparison_rejects_missing_or_incomplete_rasters_before_measurement() {
    let valid = [0; 8];
    for (a, b) in [(&valid[..7], &valid[..]), (&valid[..], &valid[..7])] {
        assert_eq!(
            compare_rgba8(a, b, 1, 2),
            Err(StatisticsError::InputLength {
                expected: 8,
                actual: 7
            })
        );
    }
    assert_eq!(
        compare_rgba8(&[], &[], 0, 1),
        Err(StatisticsError::ZeroExtent)
    );
    assert_eq!(
        compare_rgba8(&[], &[], u32::MAX, u32::MAX),
        Err(StatisticsError::ImageTooLarge)
    );
}
