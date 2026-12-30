//! Public calibration and solved-camera conversion without backend features.
use fluxen::algorithms::{
    calibration::LensCalibration,
    scene::{Error, SolveCalibration, SolveCalibrationError, SolveLens},
};

const EXTENT: [u32; 2] = [997, 801];
const FOCAL: f32 = 700.01;

fn lens() -> LensCalibration {
    LensCalibration {
        extent: EXTENT,
        principal_px: [498.5, 400.5],
        focal_px: f64::from(FOCAL),
        k1: 0.,
    }
}

#[test]
fn odd_raster_and_binary32_film_gate_preserve_the_authored_projection() {
    for source in [
        SolveLens::Unspecified,
        SolveLens::File(lens()),
        SolveLens::Undistorted(lens()),
    ] {
        let calibration = SolveCalibration::new(EXTENT, FOCAL, source).unwrap();
        assert_eq!(calibration.extent(), EXTENT);
        assert_eq!(calibration.focal_px(), FOCAL);
        let camera = calibration
            .camera([1.25, -2., 3.], [12., -3., 90.])
            .unwrap();
        assert_eq!(camera.position_m, [1.25, -2., 3.]);
        assert_eq!(camera.rotation_deg, [12., -3., 90.]);
        assert_eq!(camera.aperture_mm, 36.);
        // The binary32 product is rounded before division. A single final
        // narrowing from binary64 would produce the adjacent 0x41ca35a3.
        assert_eq!(camera.focal_mm.to_bits(), 0x41ca35a2);
        assert_eq!((camera.near_m, camera.far_m), (0.001, 100000.));
    }
}

#[test]
fn calibrated_file_and_corrected_plate_require_different_radial_evidence() {
    let radial = LensCalibration {
        k1: 0.125,
        ..lens()
    };
    assert!(SolveCalibration::new(EXTENT, FOCAL, SolveLens::Undistorted(radial)).is_ok());
    assert_eq!(
        SolveCalibration::new(EXTENT, FOCAL, SolveLens::File(radial)),
        Err(SolveCalibrationError::LensGeometry)
    );
    for bad in [
        LensCalibration {
            principal_px: [498., 400.5],
            ..lens()
        },
        LensCalibration {
            extent: [997, 802],
            ..lens()
        },
        LensCalibration {
            k1: f64::NAN,
            ..lens()
        },
    ] {
        assert_eq!(
            SolveCalibration::new(EXTENT, FOCAL, SolveLens::Undistorted(bad)),
            Err(SolveCalibrationError::LensGeometry)
        );
    }
    let same = LensCalibration {
        focal_px: f64::from(FOCAL) + 0.000001,
        ..lens()
    };
    assert!(SolveCalibration::new(EXTENT, FOCAL, SolveLens::File(same)).is_ok());
    let different = LensCalibration {
        focal_px: f64::from(FOCAL) + 0.0001,
        ..lens()
    };
    assert_eq!(
        SolveCalibration::new(EXTENT, FOCAL, SolveLens::File(different)),
        Err(SolveCalibrationError::LensFocal)
    );
}

#[test]
fn film_gate_and_pose_limits_are_checked_after_the_legacy_rounding_steps() {
    for extent in [[0, 1], [1, 0], [4097, 1], [1, 4097]] {
        assert_eq!(
            SolveCalibration::new(extent, 1., SolveLens::Unspecified),
            Err(SolveCalibrationError::Extent)
        );
    }
    for focal in [0., -1., f32::NAN, f32::INFINITY, f32::MAX, 0.099, 1000.1] {
        assert_eq!(
            SolveCalibration::new([36, 1], focal, SolveLens::Unspecified),
            Err(SolveCalibrationError::FilmGate)
        );
    }
    for focal in [0.1, 1000.] {
        assert!(SolveCalibration::new([36, 4096], focal, SolveLens::Unspecified).is_ok());
    }
    let calibration = SolveCalibration::new([1000, 800], 720., SolveLens::Unspecified).unwrap();
    let camera = calibration
        .camera([10000.0001, 0., -0.], [360.000001, 0., 0.])
        .unwrap();
    assert_eq!(camera.position_m[0], 10000.);
    assert_eq!(camera.position_m[2].to_bits(), (-0_f32).to_bits());
    assert_eq!(camera.rotation_deg[0], 360.);
    assert_eq!(camera.focal_mm, 25.92);
    for (position, rotation) in [
        ([10000.01, 0., 0.], [0.; 3]),
        ([0.; 3], [0., 361., 0.]),
        ([0.; 3], [0., 0., f64::NAN]),
        ([f64::MAX, 0., 0.], [0.; 3]),
    ] {
        assert_eq!(
            calibration.camera(position, rotation).unwrap_err(),
            Error::Camera
        );
    }
}
