//! Analytic fixed-pose witnesses through the public camera facade.
use fluxen::algorithms::scene::{
    MAX_POSE_ASSESSMENT_PAIRS, Pair, PairAssessmentError, PairAssessmentKind, PairResiduals,
    assess_two_view_pose,
};

const EXTENT: [u32; 2] = [128, 128];
const FOCAL: f64 = 128.;
const POSE: ([f64; 3], [f64; 3]) = ([2., 0., 0.], [0.; 3]);

fn pair(id: u64, first: [f64; 2], second: [f64; 2]) -> Pair {
    Pair { id, first, second }
}

fn near(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} vs {expected}"
    );
}

fn world(result: PairResiduals, expected: [f64; 3]) {
    for (actual, expected) in result.world_m.into_iter().zip(expected) {
        near(actual, expected, 1e-10);
    }
}

#[test]
fn known_pose_classifies_each_pair_including_unusable_and_over_cutoff_rows() {
    let pairs = [
        pair(30, [66., 62.], [62., 66.]),
        pair(10, [72., 60.], [56., 60.]),
        pair(50, [63., 64.], [65., 64.]),
        pair(40, [80., 80.], [80., 80.]),
        pair(20, [65., 63.], [63., 65.]),
    ];
    let results = assess_two_view_pose(&pairs, EXTENT, FOCAL, POSE, 2.).unwrap();
    let reversed = assess_two_view_pose(
        &pairs.into_iter().rev().collect::<Vec<_>>(),
        EXTENT,
        FOCAL,
        POSE,
        2.,
    )
    .unwrap();
    assert_eq!(results, reversed);
    assert_eq!(
        results.iter().map(|row| row.id).collect::<Vec<_>>(),
        [10, 20, 30, 40, 50]
    );

    let PairAssessmentKind::Accepted(exact) = results[0].kind else {
        panic!("expected the independently projected point");
    };
    // The cameras are (0,0,0) and (2,0,0), looking parallel down -Z.
    // A world point at (1, 0.5, -16) has raster centers (72,60) and (56,60).
    world(exact, [1., 0.5, -16.]);
    for error in exact.error_px {
        near(error, 0., 1e-11);
    }

    // Symmetric skew: with pixel offsets (+u, -u) and (-u, +u),
    // the midpoint is (1, 0, -128/(2u)) by mirror symmetry. Its
    // horizontal projections are +-2u from the center and Y remains 64.
    let PairAssessmentKind::Accepted(small) = results[1].kind else {
        panic!("a residual of sqrt(2) is below the two-pixel cutoff");
    };
    let PairAssessmentKind::ReprojectionRejected(large) = results[2].kind else {
        panic!("a residual of sqrt(8) is above the two-pixel cutoff");
    };
    for (witness, u) in [(small, 1.), (large, 2.)] {
        world(witness, [1., 0., -64. / u]);
        for (actual, expected) in witness
            .residual_px
            .into_iter()
            .flatten()
            .zip([-u, -u, u, u])
        {
            near(actual, expected, 1e-11);
        }
        for error in witness.error_px {
            near(error, u * std::f64::consts::SQRT_2, 1e-11);
        }
    }
    assert_eq!(results[3].kind, PairAssessmentKind::LowParallax);
    assert_eq!(results[4].kind, PairAssessmentKind::BehindCamera);

    let boundary = large.error_px[0].max(large.error_px[1]);
    assert!(matches!(
        assess_two_view_pose(&[pairs[0]], EXTENT, FOCAL, POSE, boundary).unwrap()[0].kind,
        PairAssessmentKind::Accepted(_)
    ));
    assert!(matches!(
        assess_two_view_pose(&[pairs[0]], EXTENT, FOCAL, POSE, boundary.next_down()).unwrap()[0]
            .kind,
        PairAssessmentKind::ReprojectionRejected(_)
    ));
}

#[test]
fn known_pose_preserves_signed_camera_translation_and_xyz_rotation() {
    // The second center is (-2,0,0) with +90-degree local-to-world roll.
    // World (-1,0.5,-16) maps to second-camera local (0.5,-1,-16).
    let input = [pair(7, [56., 60.], [68., 72.])];
    let rows =
        assess_two_view_pose(&input, EXTENT, FOCAL, ([-2., 0., 0.], [0., 0., 90.]), 2.).unwrap();
    let PairAssessmentKind::Accepted(result) = rows[0].kind else {
        panic!("expected a correctly rotated known camera");
    };
    world(result, [-1., 0.5, -16.]);
    assert!(result.error_px.into_iter().all(|error| error < 1e-11));
}

#[test]
fn known_pose_composes_noncommuting_xyz_angles_in_authored_order() {
    // Apply each literal axis permutation independently. Rx(90) maps
    // (x,y,z) to (x,-z,y), Ry(180) to (-x,y,-z), and Rz(90) to (-y,x,z).
    // In authored X/Y/Z order their composition maps (x,y,z) to (z,-x,-y).
    // From camera center (16,2,-14), the local points (1,2,-16) and
    // (-1,2,-16) give world points (0,1,-16) and (0,3,-16).
    let pairs = [
        pair(42, [64., 40.], [56., 48.]),
        pair(7, [64., 56.], [72., 48.]),
    ];
    let rows = assess_two_view_pose(
        &pairs,
        EXTENT,
        FOCAL,
        ([16., 2., -14.], [90., 180., 90.]),
        2.,
    )
    .unwrap();
    for (row, (id, expected)) in rows.iter().zip([(7, [0., 1., -16.]), (42, [0., 3., -16.])]) {
        assert_eq!(row.id, id);
        let PairAssessmentKind::Accepted(point) = row.kind else {
            panic!("expected accepted noncommuting XYZ orientation for {id}");
        };
        world(point, expected);
        for residual in point.residual_px.into_iter().flatten() {
            near(residual, 0., 1e-11);
        }
        for error in point.error_px {
            near(error, 0., 1e-11);
        }
    }
}

#[test]
fn pose_assessment_rejects_structural_errors_and_distinguishes_numeric_rows() {
    use PairAssessmentError as Error;
    let valid = pair(7, [72., 60.], [56., 60.]);
    let assess = |pairs: &[Pair]| assess_two_view_pose(pairs, EXTENT, FOCAL, POSE, 2.);
    assert_eq!(assess(&[]), Err(Error::PairCount));
    assert_eq!(
        assess(&[valid; MAX_POSE_ASSESSMENT_PAIRS + 1]),
        Err(Error::PairCount)
    );
    assert_eq!(
        assess(&[valid, valid]),
        Err(Error::Conflict {
            first: 7,
            second: 7
        })
    );
    let duplicate = pair(42, [71., 60.], valid.second);
    assert_eq!(
        assess(&[duplicate, valid]),
        Err(Error::Conflict {
            first: 7,
            second: 42
        })
    );
    for invalid in [[128., 0.], [f64::NAN, 0.], [-1., 0.]] {
        assert_eq!(
            assess(&[pair(8, valid.first, invalid)]),
            Err(Error::Pixel { id: 8 })
        );
    }
    assert_eq!(
        assess_two_view_pose(&[valid], [0, 128], FOCAL, POSE, 2.),
        Err(Error::Calibration),
    );
    assert_eq!(
        assess_two_view_pose(&[valid], EXTENT, FOCAL, POSE, 0.),
        Err(Error::Calibration),
    );
    for pose in [
        ([f64::INFINITY, 0., 0.], [0.; 3]),
        ([0.; 3], [0.; 3]),
        ([f64::from_bits(1), 0., 0.], [0.; 3]),
        ([-f64::MIN_POSITIVE.next_down(); 3], [0.; 3]),
        (POSE.0, [f64::NAN, 0., 0.]),
        (POSE.0, [361., 0., 0.]),
    ] {
        assert_eq!(
            assess_two_view_pose(&[valid], EXTENT, FOCAL, pose, 2.),
            Err(Error::Pose)
        );
    }

    // The exact minimum normal component passes pose admission, regardless
    // of any geometry limits imposed on individual pairs at this scale.
    let near_floor = assess_two_view_pose(
        &[valid],
        EXTENT,
        FOCAL,
        ([f64::MIN_POSITIVE, 0., 0.], [0.; 3]),
        2.,
    )
    .unwrap();
    assert_eq!(near_floor[0].id, valid.id);

    // A finite but extreme metric baseline makes the known positive depth
    // exceed the binary64 range. It cannot be reported as a reprojection miss.
    let rows =
        assess_two_view_pose(&[valid], EXTENT, FOCAL, ([f64::MAX, 0., 0.], [0.; 3]), 2.).unwrap();
    assert_eq!(rows[0].kind, PairAssessmentKind::Numerical);
}

#[test]
fn pose_assessment_admits_the_entire_bounded_pool_without_fitting_it() {
    let pairs: Vec<_> = (0..MAX_POSE_ASSESSMENT_PAIRS)
        .rev()
        .map(|index| {
            let x = 20. + (index % 16) as f64;
            let y = 20. + (index / 16) as f64;
            pair(index as u64 + 1, [x, y], [x - 8., y])
        })
        .collect();
    let results = assess_two_view_pose(&pairs, EXTENT, FOCAL, POSE, 2.).unwrap();
    assert_eq!(results.len(), MAX_POSE_ASSESSMENT_PAIRS);
    for (index, result) in results.iter().enumerate() {
        assert_eq!(result.id, index as u64 + 1);
        let PairAssessmentKind::Accepted(point) = result.kind else {
            panic!("point {} should pass the known pose", result.id);
        };
        near(point.world_m[2], -32., 1e-10);
        assert!(point.error_px.into_iter().all(|error| error < 1e-11));
    }
}
