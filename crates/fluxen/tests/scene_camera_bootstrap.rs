//! Public bootstrap witnesses from independent known-camera projections.

use fluxen::algorithms::scene::{
    CameraBootstrapError, CameraBootstrapRole, CameraBootstrapSettings,
    MAX_CAMERA_BOOTSTRAP_ATTEMPTS, MAX_CAMERA_BOOTSTRAP_PAIRS, Pair, select_camera_bootstrap,
    solve,
};

const EXTENT: [u32; 2] = [1280, 720];
const FOCAL: f64 = 880.;
const CENTER: [f64; 3] = [-0.8, 0.48, 0.36];
const ANGLES: [f64; 3] = [2., -5., 3.];
const CUTOFF: f64 = 2.;
const SITES: [[f64; 2]; 12] = [
    [258., 144.],
    [494., 158.],
    [769., 131.],
    [999., 145.],
    [252., 334.],
    [482., 352.],
    [795., 347.],
    [1027., 373.],
    [274., 531.],
    [509., 574.],
    [756., 553.],
    [1007., 559.],
];

fn baseline() -> f64 {
    CENTER[0].hypot(CENTER[1]).hypot(CENTER[2])
}

fn settings() -> CameraBootstrapSettings {
    CameraBootstrapSettings {
        extent: EXTENT,
        focal_px: FOCAL,
        baseline_m: baseline(),
        threshold_px: CUTOFF,
    }
}

fn project(point: [f64; 3], center: [f64; 3], angles: [f64; 3]) -> [f64; 2] {
    let [(sx, cx), (sy, cy), (sz, cz)] = angles.map(|a| a.to_radians().sin_cos());
    let [x, y, z] = [0, 1, 2].map(|i| point[i] - center[i]);
    // Apply inverse Z, Y, X rotations without the scene projection helpers.
    let [x, y, z] = [cz * x + sz * y, -sz * x + cz * y, z];
    let [x, y, z] = [cy * x - sy * z, y, sy * x + cy * z];
    let [x, y, z] = [x, cx * y + sx * z, -sx * y + cx * z];
    assert!(z < 0.);
    [640. - FOCAL * x / z, 360. + FOCAL * y / z]
}

fn group(start_id: u64, offset: f64, planar: bool, noise: f64) -> Vec<Pair> {
    SITES
        .iter()
        .enumerate()
        .map(|(index, &[u, v])| {
            let depth = if planar {
                7.
            } else {
                4. + (index * 5 % 11) as f64 * 0.47 + offset * 0.003
            };
            let x = u + offset;
            let y = v - offset * 0.5;
            let point = [
                (x - 640.) * depth / FOCAL,
                (360. - y) * depth / FOCAL,
                -depth,
            ];
            let first = project(point, [0.; 3], [0.; 3]);
            let mut second = project(point, CENTER, ANGLES);
            second[index % 2] += if index % 3 == 0 { -noise } else { noise };
            Pair {
                id: start_id + index as u64,
                first,
                second,
            }
        })
        .collect()
}

fn fit_with_bad_first_ids() -> Vec<Pair> {
    let mut fit = (1..=12)
        .map(|id| {
            let i = id as f64;
            Pair {
                id,
                first: [635. + i * 0.2, 354. + i * 0.3],
                second: [630. + i * 0.3, 355. + i * 0.2],
            }
        })
        .collect::<Vec<_>>();
    fit.extend(group(40, 0., false, 0.));
    fit
}

#[test]
fn camera_bootstrap_spreads_the_fit_and_is_invariant_under_permutation_and_audit() {
    let fit = fit_with_bad_first_ids();
    assert!(solve(&fit[..12], EXTENT, FOCAL, baseline(), CUTOFF).is_err());
    let rank = group(100, 17., false, 0.01);
    let audit = group(200, -17., false, 0.01);
    let select = |fit: &[Pair], rank: &[Pair], audit: &[Pair]| {
        select_camera_bootstrap(fit, rank, audit, settings(), || false)
    };
    let good = select(&fit, &rank, &audit).unwrap();
    assert!((8..=12).contains(&good.fit_ids.len()));
    assert!(good.fit_ids.iter().any(|&id| id >= 40));
    assert!(good.attempted_subsets <= MAX_CAMERA_BOOTSTRAP_ATTEMPTS);
    assert_eq!(good.ranking.accepted, 12);
    assert_eq!(good.confirmation.accepted, 12);
    assert!(
        good.ranking
            .accepted_cells
            .into_iter()
            .all(|count| count >= 3)
    );
    for (actual, expected) in good.solution.position_m.into_iter().zip(CENTER) {
        assert!(
            (actual - expected).abs() < 0.02,
            "position {actual} vs {expected}"
        );
    }
    for (actual, expected) in good.solution.rotation_deg.into_iter().zip(ANGLES) {
        assert!(
            (actual - expected).abs() < 0.2,
            "rotation {actual} vs {expected}"
        );
    }
    let reversed = |values: &[Pair]| values.iter().rev().copied().collect::<Vec<_>>();
    let restored = select(&reversed(&fit), &reversed(&rank), &reversed(&audit)).unwrap();
    assert_eq!(restored.fit_ids, good.fit_ids);
    assert_eq!(restored.attempted_subsets, good.attempted_subsets);
    assert_eq!(restored.solution.position_m, good.solution.position_m);
    assert_eq!(restored.solution.rotation_deg, good.solution.rotation_deg);
    assert_eq!(restored.ranking, good.ranking);
    assert_eq!(restored.confirmation, good.confirmation);

    let mut withheld = group(200, -25., false, 0.);
    for observation in &mut withheld {
        observation.second[1] += if observation.second[1] < 360. {
            105.
        } else {
            -105.
        };
    }
    let CameraBootstrapError::ConfirmationFailed {
        fit_ids,
        ranking,
        confirmation,
        attempted_subsets,
    } = select(&fit, &rank, &withheld).unwrap_err()
    else {
        panic!("bad held-out observations should reject the selected candidate");
    };
    assert_eq!(fit_ids, good.fit_ids);
    assert_eq!(*ranking, good.ranking);
    assert_eq!(attempted_subsets, good.attempted_subsets);
    assert_eq!(confirmation.rows.len(), withheld.len());
    assert!(confirmation.accepted < 9);
}

#[test]
fn camera_bootstrap_rejects_structural_errors_and_insufficient_evidence() {
    let fit = group(40, 0., false, 0.);
    let rank = group(100, 17., false, 0.);
    let audit = group(200, -17., false, 0.);
    let select = |fit: &[Pair], rank: &[Pair], audit: &[Pair]| {
        select_camera_bootstrap(fit, rank, audit, settings(), || false)
    };
    assert!(matches!(
        select(&fit, &rank[..7], &audit),
        Err(CameraBootstrapError::InsufficientRole {
            role: CameraBootstrapRole::Ranking,
            supplied: 7
        })
    ));
    assert!(matches!(
        select(&fit, &rank, &audit[..7]),
        Err(CameraBootstrapError::InsufficientRole {
            role: CameraBootstrapRole::Confirmation,
            supplied: 7
        })
    ));
    assert!(matches!(
        select(&vec![fit[0]; MAX_CAMERA_BOOTSTRAP_PAIRS + 1], &rank, &audit),
        Err(CameraBootstrapError::PairCount)
    ));
    let mut wrong = audit.clone();
    wrong[0].id = rank[0].id;
    assert!(matches!(
        select(&fit, &rank, &wrong),
        Err(CameraBootstrapError::Conflict { .. })
    ));
    wrong[0].id = audit[0].id;
    wrong[0].second[0] = f64::NAN;
    assert!(matches!(
        select(&fit, &rank, &wrong),
        Err(CameraBootstrapError::Pixel { id: 200, .. })
    ));
    assert!(matches!(
        select_camera_bootstrap(
            &fit,
            &rank,
            &audit,
            CameraBootstrapSettings {
                baseline_m: 0.,
                ..settings()
            },
            || false
        ),
        Err(CameraBootstrapError::Calibration)
    ));
    assert!(matches!(
        select_camera_bootstrap(&fit, &rank, &audit, settings(), || true),
        Err(CameraBootstrapError::Cancelled)
    ));
}

#[test]
fn camera_bootstrap_keeps_the_planar_veto_and_requires_distributed_ranking() {
    let planar = group(40, 0., true, 0.);
    let clean = group(40, 0., false, 0.);
    let rank = group(100, 17., false, 0.);
    let audit = group(200, -17., false, 0.);
    assert!(matches!(
        select_camera_bootstrap(&planar, &rank, &audit, settings(), || false),
        Err(CameraBootstrapError::NoCandidate { .. })
    ));
    let cluster = (0..8)
        .map(|index| {
            let x = 610. + 2. * index as f64;
            let y = 325. + 2. * (index * 3 % 7) as f64;
            let z = 7. + index as f64 * 0.03;
            let point = [(x - 640.) * z / FOCAL, (360. - y) * z / FOCAL, -z];
            Pair {
                id: 300 + index,
                first: [x, y],
                second: project(point, CENTER, ANGLES),
            }
        })
        .collect::<Vec<_>>();
    assert!(matches!(
        select_camera_bootstrap(&clean, &cluster, &audit, settings(), || false),
        Err(CameraBootstrapError::NoCandidate { .. })
    ));
}
