//! Held-out packed straight RGBA8 images with independent radial references.
use fluxen::algorithms::calibration::{
    CalibrationError, LensCalibration, RadialDirection, RadialWarp, RadialWarpError,
    warp_rgba8_radial,
};

const LENS: LensCalibration = LensCalibration {
    extent: [3, 3],
    principal_px: [1.5, 1.5],
    focal_px: 1.,
    k1: 8. / 27.,
};

const BLACK: [u8; 4] = [0; 4];
const CORNER: [u8; 4] = [128, 0, 0, 160];
const CENTER: [u8; 4] = [64, 128, 192, 240];
const PLATE: [[u8; 4]; 9] = [
    CORNER, BLACK, BLACK, BLACK, CENTER, BLACK, BLACK, BLACK, BLACK,
];

#[test]
fn undistort_pulls_measured_samples_with_partial_corner_coverage() {
    // Each corner moves outward by 16/27 on both axes. The surviving
    // corner tap contributes (11/27)^2, and the center is stationary.
    let expected = [
        [21, 0, 0, 27],
        BLACK,
        BLACK,
        BLACK,
        CENTER,
        BLACK,
        BLACK,
        BLACK,
        BLACK,
    ];
    let warp = RadialWarp {
        lens: LENS,
        direction: RadialDirection::Undistort,
    };
    assert_eq!(
        warp_rgba8_radial(PLATE.as_flattened(), warp).unwrap(),
        expected.as_flattened()
    );
}

#[test]
fn redistort_pulls_ideal_samples_on_both_axes() {
    // A diagonal ideal offset of (3/4, 3/4) maps to (1, 1).
    // Corner and center weights are 9/16 and 1/16. On the axes
    // t + 8t³/27 = 1 has its real root between 0.83036 and 0.83037.
    let axis = [11, 22, 33, 41];
    let diagonal = [4, 8, 12, 15];
    let expected = [
        [76, 8, 12, 105],
        axis,
        diagonal,
        axis,
        CENTER,
        axis,
        diagonal,
        axis,
        diagonal,
    ];
    let warp = RadialWarp {
        lens: LENS,
        direction: RadialDirection::Redistort,
    };
    assert_eq!(
        warp_rgba8_radial(PLATE.as_flattened(), warp).unwrap(),
        expected.as_flattened()
    );
}

#[test]
fn one_row_rounds_half_up_and_preserves_transparent_rgb() {
    let lens = LensCalibration {
        extent: [3, 1],
        principal_px: [1.5, 0.5],
        k1: 0.5,
        ..LENS
    };
    let warp = RadialWarp {
        lens,
        direction: RadialDirection::Undistort,
    };
    let input = [1, 3, 255, 0, 0, 0, 0, 0, 255, 1, 0, 255];
    assert_eq!(
        warp_rgba8_radial(&input, warp).unwrap(),
        [1, 2, 128, 0, 0, 0, 0, 0, 128, 1, 0, 128]
    );
    let far = RadialWarp {
        lens: LensCalibration { k1: 1e20, ..lens },
        ..warp
    };
    assert_eq!(warp_rgba8_radial(&input, far).unwrap(), [0; 12]);
}

#[test]
fn negative_k1_inverts_to_an_exterior_ideal_center() {
    let lens = LensCalibration {
        extent: [7, 1],
        principal_px: [3.5, 0.5],
        focal_px: 8.,
        k1: -1.,
    };
    // The measured edge radius 3 comes from ideal radius 4. The edge
    // has no visible taps, even though the neighboring pixels are opaque.
    let warp = RadialWarp {
        lens,
        direction: RadialDirection::Redistort,
    };
    let result = warp_rgba8_radial(&[255; 28], warp).unwrap();
    assert_eq!(&result[..4], &BLACK);
    assert_eq!(&result[4..24], &[255; 20]);
    assert_eq!(&result[24..], &BLACK);
}

#[test]
fn identity_and_errors_apply_to_both_directions() {
    let input = [9, 8, 7, 0, 0, 255, 2, 128];
    for direction in [RadialDirection::Undistort, RadialDirection::Redistort] {
        let lens = LensCalibration {
            extent: [1, 2],
            principal_px: [-5., 2.],
            k1: 0.,
            ..LENS
        };
        let warp = RadialWarp { lens, direction };
        assert_eq!(warp_rgba8_radial(&input, warp).unwrap(), input);
        for actual in [0, 7, 9] {
            let bytes = [0; 9];
            assert_eq!(
                warp_rgba8_radial(&bytes[..actual], warp),
                Err(RadialWarpError::InputLength {
                    expected: 8,
                    actual
                })
            );
        }
        for (lens, error) in [
            (
                LensCalibration {
                    extent: [0, 3],
                    ..LENS
                },
                CalibrationError::InvalidCalibration,
            ),
            (
                LensCalibration { k1: -1., ..LENS },
                CalibrationError::UnsafeDomain,
            ),
        ] {
            assert_eq!(
                warp_rgba8_radial(&[], RadialWarp { lens, direction }),
                Err(RadialWarpError::Calibration(error))
            );
        }
    }
}
