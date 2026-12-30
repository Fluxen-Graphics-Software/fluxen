//! Analytic radial calibration cases through the public facade.
use fluxen::algorithms::calibration::{
    CalibrationError, LensCalibration, ideal_center, measured_center,
};

const LENS: LensCalibration = LensCalibration {
    extent: [7, 9],
    principal_px: [3.5, 4.5],
    focal_px: 10.,
    k1: 1.,
};

fn near(actual: [f64; 2], expected: [f64; 2], tolerance: f64) {
    for axis in 0..2 {
        assert!(
            (actual[axis] - expected[axis]).abs() <= tolerance,
            "axis {axis}: {actual:?} vs {expected:?}"
        );
    }
}

#[test]
fn signed_radial_scale_on_a_three_four_five_triangle() {
    // A radius of 5 at focal 10 gives a scale of 1 + k1/4.
    for (k1, measured) in [(1., [7.25, 9.5]), (-0.5, [6.125, 8.])] {
        let lens = LensCalibration { k1, ..LENS };
        let ideal = [6.5, 8.5];
        assert_eq!(measured_center(&lens, ideal), Ok(measured));
        if k1 > 0. {
            assert_eq!(
                ideal_center(&lens, measured),
                Err(CalibrationError::OutsideRaster)
            );
        } else {
            near(ideal_center(&lens, measured).unwrap(), ideal, 2e-12);
        }
    }
    let wide = LensCalibration {
        extent: [11, 11],
        ..LENS
    };
    near(ideal_center(&wide, [7.25, 9.5]).unwrap(), [6.5, 8.5], 2e-12);
}

#[test]
fn inverse_selects_the_central_root_even_outside_the_ideal_raster() {
    // On this row, r - r³/64 maps radius 4 to 3. The outer root is inadmissible.
    let lens = LensCalibration {
        extent: [7, 1],
        principal_px: [3.5, 0.5],
        k1: -1.5625,
        ..LENS
    };
    for (measured, ideal) in [([0.5, 0.5], [-0.5, 0.5]), ([6.5, 0.5], [7.5, 0.5])] {
        near(ideal_center(&lens, measured).unwrap(), ideal, 2e-12);
        // The sqrt, division, square and fused add can round the normalized radius.
        near(
            measured_center(&lens, ideal).unwrap(),
            measured,
            8. * f64::EPSILON,
        );
    }
    assert_eq!(
        measured_center(&lens, [9.5, 0.5]),
        Err(CalibrationError::Fold)
    );
}

#[test]
fn identity_is_exact_and_measured_bounds_are_inclusive() {
    let lens = LensCalibration {
        k1: -0.,
        principal_px: [-2., 99.],
        ..LENS
    };
    for point in [[0.5, 0.5], [6.5, 8.5], [1.25, 6.75]] {
        assert_eq!(ideal_center(&lens, point), Ok(point));
        assert_eq!(measured_center(&lens, point), Ok(point));
    }
    for point in [[0.49, 0.5], [6.51, 0.5], [0.5, 0.49], [0.5, 8.51]] {
        assert_eq!(
            ideal_center(&lens, point),
            Err(CalibrationError::OutsideRaster)
        );
        assert_eq!(measured_center(&lens, point), Ok(point));
    }
    assert_eq!(
        ideal_center(&LENS, LENS.principal_px),
        Ok(LENS.principal_px)
    );
    assert_eq!(
        measured_center(&LENS, LENS.principal_px),
        Ok(LENS.principal_px)
    );
}

#[test]
fn invalid_parameters_and_unsafe_domains_precede_point_handling() {
    for lens in [
        LensCalibration {
            extent: [0, 1],
            ..LENS
        },
        LensCalibration {
            extent: [1, 4097],
            ..LENS
        },
        LensCalibration {
            principal_px: [f64::NAN, 0.],
            ..LENS
        },
        LensCalibration {
            focal_px: 0.,
            ..LENS
        },
        LensCalibration {
            focal_px: -1.,
            ..LENS
        },
        LensCalibration {
            focal_px: f64::INFINITY,
            ..LENS
        },
        LensCalibration {
            k1: f64::NEG_INFINITY,
            ..LENS
        },
    ] {
        assert_eq!(lens.validate(), Err(CalibrationError::InvalidCalibration));
        assert_eq!(
            ideal_center(&lens, [0.5, 0.5]),
            Err(CalibrationError::InvalidCalibration)
        );
        assert_eq!(
            measured_center(&lens, [0.5, 0.5]),
            Err(CalibrationError::InvalidCalibration)
        );
    }
    let margin = |d: f64| LensCalibration {
        extent: [3, 1],
        principal_px: [1.5, 0.5],
        focal_px: 1.,
        k1: (d - 1.) / 6.75,
    };
    for lens in [
        margin(0.),
        margin(0.5e-6),
        LensCalibration {
            focal_px: f64::MAX,
            ..LENS
        },
        LensCalibration {
            focal_px: f64::MIN_POSITIVE,
            ..LENS
        },
    ] {
        assert_eq!(lens.validate(), Err(CalibrationError::UnsafeDomain));
        assert_eq!(
            ideal_center(&lens, lens.principal_px),
            Err(CalibrationError::UnsafeDomain)
        );
        assert_eq!(
            measured_center(&lens, lens.principal_px),
            Err(CalibrationError::UnsafeDomain)
        );
    }
    assert_eq!(margin(2e-6).validate(), Ok(()));
    assert_eq!(
        LensCalibration {
            extent: [4096, 1],
            ..LENS
        }
        .validate(),
        Ok(())
    );
}

#[test]
fn arithmetic_errors_and_small_corrections_are_distinct_from_identity() {
    assert_eq!(
        ideal_center(&LENS, [f64::NAN, 0.5]),
        Err(CalibrationError::Arithmetic)
    );
    assert_eq!(
        measured_center(&LENS, [f64::MAX, 0.5]),
        Err(CalibrationError::Arithmetic)
    );
    let lens = LensCalibration {
        principal_px: [-100_000_000., 0.5],
        focal_px: 100_000_000.,
        k1: 1e-17,
        ..LENS
    };
    // The scale rounds to one, but the horizontal correction is about 1e-9 pixels.
    let point = [0.5, 0.5];
    near(
        ideal_center(&lens, point).unwrap(),
        [0.5 - 1e-9, 0.5],
        1e-15,
    );
    near(
        measured_center(&lens, point).unwrap(),
        [0.5 + 1e-9, 0.5],
        1e-15,
    );
}
