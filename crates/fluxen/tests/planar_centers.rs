//! Independent center-coordinate and calibrated planar fit witnesses.
use fluxen::algorithms::{
    CenterFitError, PlanarCenters, PlanarDirection, PlanarFit, PlanarFitError,
    calibration::{CalibratedFitError, CalibrationError, LensCalibration, planar_diagnostics},
};

const LENS: LensCalibration = LensCalibration {
    extent: [65, 65],
    principal_px: [32.5, 32.5],
    focal_px: 16.,
    k1: 0.125,
};

fn measured() -> Vec<PlanarCenters> {
    // The ideal grid has offsets -8, 0, 8 on each axis. The measured
    // offset is (x, y) times 1 + (x² + y²)/2048. The middle observation
    // has an additional 8-pixel vertical displacement in ideal space.
    [
        ([24., 24.], [32.5, 24.25]),
        ([32.5, 24.25], [41., 24.]),
        ([41., 24.], [51., 23.25]),
        ([24.25, 32.5], [32.5, 32.5]),
        ([32.5, 32.5], [41., 41.]),
        ([40.75, 32.5], [50.5, 32.5]),
        ([24., 41.], [32.5, 40.75]),
        ([32.5, 40.75], [41., 41.]),
        ([41., 41.], [51., 41.75]),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (reference_px, current_px))| PlanarCenters {
        id: 20 + i as u64,
        reference_px,
        current_px,
    })
    .collect()
}

#[test]
fn ideal_residuals_match_a_known_translation_and_one_edited_vote() {
    let mut pairs = measured();
    for corrected in [false, true] {
        if corrected {
            pairs[4].current_px = [40.75, 32.5];
        }
        let rows = planar_diagnostics(&LENS, &pairs, 0.25).unwrap();
        pairs.reverse();
        assert_eq!(planar_diagnostics(&LENS, &pairs, 0.25).unwrap(), rows);
        assert_eq!(rows.len(), 9);
        for (i, row) in rows.iter().enumerate() {
            let x = 24.5 + 8. * (i % 3) as f64;
            let y = 24.5 + 8. * (i / 3) as f64;
            let miss = if !corrected && i == 4 { 8. } else { 0. };
            assert_eq!(row.id, 20 + i as u64);
            for (point, expected) in [
                (row.reference_ideal_px, [x, y]),
                (row.current_ideal_px, [x + 8., y + miss]),
            ] {
                assert!((point[0] - expected[0]).hypot(point[1] - expected[1]) < 1e-10);
            }
            assert_eq!(row.inlier, miss == 0.);
            for error in [row.forward_ideal_px, row.inverse_ideal_px] {
                assert!((error - miss).abs() < 1e-7, "ID {}: {error}", row.id);
            }
        }
    }
}

#[test]
fn center_fit_rotates_about_the_correct_half_pixel_origin() {
    let pairs: Vec<_> = [
        [8.5, 8.5],
        [40.5, 8.5],
        [40.5, 40.5],
        [8.5, 40.5],
        [16.5, 24.5],
    ]
    .into_iter()
    .enumerate()
    .map(|(id, [x, y])| PlanarCenters {
        id: id as u64,
        reference_px: [x, y],
        current_px: [65. - y, x],
    })
    .collect();
    let fit = PlanarFit::estimate_centers(&pairs, 0.25).unwrap();
    let warp = fit
        .warp(PlanarDirection::CurrentToReference, LENS.extent)
        .unwrap();
    // Held-out current (39.5, 22.5) corresponds to reference (22.5, 25.5).
    assert_eq!(
        warp.sample_center(LENS.extent, [39.5, 22.5]),
        Some([22.5, 25.5])
    );
    let identity = LensCalibration { k1: 0., ..LENS };
    let diagnostics = planar_diagnostics(&identity, &pairs, 0.25).unwrap();
    for (a, b) in diagnostics.iter().zip(fit.residuals()) {
        assert_eq!(a.id, b.id);
        assert_eq!(a.forward_ideal_px, b.forward_px);
        assert_eq!(a.inverse_ideal_px, b.inverse_px);
        assert_eq!(a.inlier, b.inlier);
    }
}

#[test]
fn bad_measurements_are_rejected_even_on_an_outlier() {
    let mut pairs = measured();
    pairs[4].current_px = [65., 32.5];
    assert_eq!(
        planar_diagnostics(&LENS, &pairs, 0.25).unwrap_err(),
        CalibratedFitError::Point {
            id: 24,
            error: CalibrationError::OutsideRaster
        }
    );
    pairs[4].current_px = [f64::NAN, 32.5];
    assert_eq!(
        planar_diagnostics(&LENS, &pairs, 0.25).unwrap_err(),
        CalibratedFitError::Point {
            id: 24,
            error: CalibrationError::Arithmetic
        }
    );
    let lens = LensCalibration {
        focal_px: 0.,
        ..LENS
    };
    assert_eq!(
        planar_diagnostics(&lens, &pairs, 0.25).unwrap_err(),
        CalibratedFitError::Calibration(CalibrationError::InvalidCalibration)
    );
    let mut pairs = measured();
    pairs[0].id = pairs[1].id;
    assert_eq!(
        planar_diagnostics(&LENS, &pairs, 0.25).unwrap_err(),
        CalibratedFitError::Fit(CenterFitError::Fit(PlanarFitError::DuplicateId))
    );
    assert_eq!(
        PlanarFit::estimate_centers(&pairs, 0.).unwrap_err(),
        CenterFitError::Fit(PlanarFitError::InvalidThreshold)
    );
}

#[test]
fn five_votes_require_a_strict_majority_and_cohort_bounds() {
    let mut pairs: Vec<_> = [
        [10.5, 10.5],
        [80.5, 10.5],
        [80.5, 70.5],
        [10.5, 70.5],
        [38.5, 32.5],
    ]
    .into_iter()
    .enumerate()
    .map(|(i, center)| PlanarCenters {
        id: i as u64,
        reference_px: center,
        current_px: center,
    })
    .collect();
    for id in 6..=13 {
        pairs.push(PlanarCenters {
            id,
            reference_px: [26.5, 51.5],
            current_px: [6. * id as f64 + 0.5, 20.5],
        });
    }
    for size in [4, 13] {
        assert_eq!(
            PlanarFit::estimate_centers(&pairs[..size], 0.25).unwrap_err(),
            CenterFitError::Count(size)
        );
    }
    assert_eq!(
        PlanarFit::estimate_centers(&pairs[..9], 0.25)
            .unwrap()
            .inlier_count(),
        5
    );
    assert_eq!(
        PlanarFit::estimate_centers(&pairs[..10], 0.25).unwrap_err(),
        CenterFitError::Support {
            inliers: 5,
            eligible: 10
        }
    );
}
