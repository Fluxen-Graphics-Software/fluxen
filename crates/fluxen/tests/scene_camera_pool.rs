//! Public pool partition, role evidence, and calibrated bootstrap composition.

use fluxen::algorithms::scene::{
    CAMERA_BOOTSTRAP_POOL_PAIRS, CameraBootstrapPartition, CameraBootstrapSettings,
    CameraPoolError, MAX_CAMERA_BOOTSTRAP_ATTEMPTS, MAX_CAMERA_BOOTSTRAP_PAIRS, Pair,
    partition_camera_bootstrap, select_camera_bootstrap,
};
use std::collections::BTreeSet;

const EXTENT: [u32; 2] = [1280, 720];
const FOCAL: f64 = 880.;
const CENTER: [f64; 3] = [-0.8, 0.48, 0.36];
const ANGLES: [f64; 3] = [2., -5., 3.];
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

fn settings() -> CameraBootstrapSettings {
    CameraBootstrapSettings {
        extent: EXTENT,
        focal_px: FOCAL,
        baseline_m: CENTER[0].hypot(CENTER[1]).hypot(CENTER[2]),
        threshold_px: 2.,
    }
}

fn project(world: [f64; 3], origin: [f64; 3], angles: [f64; 3]) -> [f64; 2] {
    let [(sx, cx), (sy, cy), (sz, cz)] = angles.map(|a| a.to_radians().sin_cos());
    let [x, y, z] = [0, 1, 2].map(|i| world[i] - origin[i]);
    // Independent world-to-camera projection with inverse Euler rotations.
    let [x, y, z] = [cz * x + sz * y, -sz * x + cz * y, z];
    let [x, y, z] = [cy * x - sy * z, y, sy * x + cy * z];
    let [x, y, z] = [x, cx * y + sx * z, -sx * y + cx * z];
    assert!(z < 0.);
    [640. - FOCAL * x / z, 360. + FOCAL * y / z]
}

fn measured_pool(count: usize) -> Vec<Pair> {
    (0..count)
        .map(|index| {
            let site = index % SITES.len();
            let band = index / SITES.len();
            let [u, v] = SITES[site];
            let u = u + 1.3 * band as f64;
            let v = v - 0.7 * band as f64;
            let depth = 4. + ((site * 5 + band * 3) % 19) as f64 * 0.32 + band as f64 * 0.01;
            let world = [
                (u - 640.) * depth / FOCAL,
                (360. - v) * depth / FOCAL,
                -depth,
            ];
            Pair {
                id: index as u64,
                first: project(world, [0.; 3], [0.; 3]),
                second: project(world, CENTER, ANGLES),
            }
        })
        .collect()
}

fn roles(partition: &CameraBootstrapPartition) -> [&[Pair]; 3] {
    [&partition.fit, &partition.ranking, &partition.confirmation]
}

type PairWords = (u64, [u64; 2], [u64; 2]);

fn pair_words(pair: &Pair) -> PairWords {
    (
        pair.id,
        pair.first.map(f64::to_bits),
        pair.second.map(f64::to_bits),
    )
}

fn fingerprint(partition: &CameraBootstrapPartition) -> [Vec<PairWords>; 3] {
    roles(partition).map(|group| group.iter().map(pair_words).collect())
}

fn divide(pairs: &[Pair]) -> CameraBootstrapPartition {
    partition_camera_bootstrap(pairs, settings(), || false).expect("valid camera pool")
}

#[test]
fn pool_admission_and_accounting_at_23_24_128_129_384_385() {
    assert_eq!(CAMERA_BOOTSTRAP_POOL_PAIRS, 24..=384);
    assert_eq!(MAX_CAMERA_BOOTSTRAP_PAIRS, 128);
    for supplied in [23, 385] {
        let pool = measured_pool(supplied);
        assert!(
            matches!(
                partition_camera_bootstrap(&pool, settings(), || false),
                Err(CameraPoolError::PairCount { supplied: count }) if count == supplied
            ),
            "wrong count error for {supplied} pairs"
        );
    }
    for supplied in [24, 25, 26, 127, 128, 129, 384] {
        let pool = measured_pool(supplied);
        let partition = divide(&pool);
        let groups = roles(&partition);
        assert!(groups.iter().all(|group| group.len() >= 8));
        let counts = match supplied {
            24 => [8, 8, 8],
            25 => [9, 8, 8],
            26 => [9, 9, 8],
            127 => [43, 42, 42],
            _ => [43, 43, 42],
        };
        assert_eq!(groups.map(<[Pair]>::len), counts);
        assert!(
            groups
                .iter()
                .all(|pairs| pairs.windows(2).all(|w| w[0].id < w[1].id))
        );
        assert!(partition.omitted_ids.windows(2).all(|w| w[0] < w[1]));
        let used: Vec<_> = groups.into_iter().flatten().collect();
        assert_eq!(used.len(), supplied.min(MAX_CAMERA_BOOTSTRAP_PAIRS));
        assert_eq!(partition.omitted_ids.len(), supplied - used.len());

        let used_ids: BTreeSet<_> = used.iter().map(|pair| pair.id).collect();
        let omitted: BTreeSet<_> = partition.omitted_ids.iter().copied().collect();
        let original_ids = pool.iter().map(|pair| pair.id).collect::<BTreeSet<_>>();
        assert_eq!(used_ids.len(), used.len(), "roles overlap at {supplied}");
        assert_eq!(omitted.len(), partition.omitted_ids.len());
        assert!(omitted.is_disjoint(&used_ids));
        assert_eq!(
            omitted.union(&used_ids).copied().collect::<BTreeSet<_>>(),
            original_ids
        );
        for pair in used {
            assert_eq!(pair_words(pair), pair_words(&pool[pair.id as usize]));
        }
    }
}

#[test]
fn zero_is_a_valid_unique_track_identity_and_pixel_words_are_preserved() {
    let mut pool = measured_pool(24);
    pool[0].first[0] = -0.0;
    let partition = divide(&pool);
    let zero = roles(&partition)
        .into_iter()
        .flatten()
        .find(|pair| pair.id == 0)
        .expect("no omissions at the exact minimum");
    assert_eq!(pair_words(zero), pair_words(&pool[0]));
}

#[test]
fn equal_coordinates_across_different_frames_are_not_a_conflict() {
    let mut pool = measured_pool(24);
    pool[1].first = pool[0].second;
    pool[1].second = pool[0].first;
    let partition = divide(&pool);
    assert!(partition.omitted_ids.is_empty());
    assert_eq!(roles(&partition).map(<[Pair]>::len), [8; 3]);
}

fn occupied_cells(group: &[Pair], second: bool) -> usize {
    group
        .iter()
        .map(|pair| {
            let [x, y] = if second { pair.second } else { pair.first };
            (
                (4. * x / f64::from(EXTENT[0])).floor() as u32,
                (3. * y / f64::from(EXTENT[1])).floor() as u32,
            )
        })
        .collect::<BTreeSet<_>>()
        .len()
}

#[test]
fn late_spatial_witnesses_reach_every_role_in_both_rasters() {
    // Every prefix of 128 pairs comes from one cell in both views.
    let mut pool = (0..360)
        .map(|id| {
            let x = 530. + 0.13 * (id % 18) as f64;
            let y = 320. + 0.16 * (id / 18) as f64;
            Pair {
                id,
                first: [x, y],
                second: [x + 12., y + 3.],
            }
        })
        .collect::<Vec<_>>();
    pool.extend(measured_pool(24).into_iter().map(|mut pair| {
        pair.id += 360;
        pair
    }));
    let scheduled = divide(&pool);
    for (role, group) in roles(&scheduled).into_iter().enumerate() {
        assert!(group.iter().any(|pair| pair.id >= 360), "role {role}");
        assert!(occupied_cells(group, false) >= 3, "role {role} reference");
        assert!(occupied_cells(group, true) >= 3, "role {role} target");
    }
    pool.reverse();
    let reversed = divide(&pool);
    assert_eq!(fingerprint(&scheduled), fingerprint(&reversed));
    assert_eq!(scheduled.omitted_ids, reversed.omitted_ids);
}

#[test]
fn whole_pool_validation_precedes_coverage_reduction() {
    let pool = measured_pool(384);
    let omitted = divide(&pool).omitted_ids[0];
    let index = omitted as usize;
    for invalid in [
        Pair {
            first: [f64::NAN, 10.],
            ..pool[index]
        },
        Pair {
            second: [15., f64::from(EXTENT[1])],
            ..pool[index]
        },
        Pair {
            second: [-0.01, 20.],
            ..pool[index]
        },
    ] {
        let mut candidate = pool.clone();
        candidate[index] = invalid;
        assert!(matches!(
            partition_camera_bootstrap(&candidate, settings(), || false),
            Err(CameraPoolError::Pixel { id }) if id == omitted
        ));
    }

    let other = usize::from(index == 0);
    let other_pair = pool[other];
    for conflict in [
        Pair {
            id: other_pair.id,
            ..pool[index]
        },
        Pair {
            first: other_pair.first,
            ..pool[index]
        },
        Pair {
            second: other_pair.second,
            ..pool[index]
        },
    ] {
        let mut candidate = pool.clone();
        candidate[index] = conflict;
        assert!(matches!(
            partition_camera_bootstrap(&candidate, settings(), || false),
            Err(CameraPoolError::Conflict { first, second })
                if [first, second] == [other_pair.id.min(conflict.id), other_pair.id.max(conflict.id)]
        ));
    }

    for invalid in [
        CameraBootstrapSettings {
            extent: [0, EXTENT[1]],
            ..settings()
        },
        CameraBootstrapSettings {
            focal_px: 0.,
            ..settings()
        },
        CameraBootstrapSettings {
            baseline_m: f64::NAN,
            ..settings()
        },
        CameraBootstrapSettings {
            threshold_px: f64::INFINITY,
            ..settings()
        },
    ] {
        assert!(matches!(
            partition_camera_bootstrap(&pool, invalid, || false),
            Err(CameraPoolError::Calibration)
        ));
    }
}

#[test]
fn cancellation_is_observed_before_and_during_the_bounded_work() {
    let pool = measured_pool(384);
    let mut complete_calls = 0;
    partition_camera_bootstrap(&pool, settings(), || {
        complete_calls += 1;
        false
    })
    .expect("successful run establishes callback progress");
    assert!(complete_calls >= 3, "only polled at start and end");

    let middle = (complete_calls / 2).max(2);
    for stop_at in [1, middle] {
        let mut calls = 0;
        assert!(matches!(
            partition_camera_bootstrap(&pool, settings(), || {
                calls += 1;
                calls >= stop_at
            }),
            Err(CameraPoolError::Cancelled)
        ));
        assert_eq!(calls, stop_at, "polled again after observing cancellation");
    }
}

#[test]
fn partition_composes_with_the_existing_camera_selector() {
    let pool = measured_pool(96);
    let partition = divide(&pool);
    let candidate = select_camera_bootstrap(
        &partition.fit,
        &partition.ranking,
        &partition.confirmation,
        settings(),
        || false,
    )
    .expect("independently projected nonplanar camera");
    assert!((8..=12).contains(&candidate.fit_ids.len()));
    assert!(candidate.attempted_subsets <= MAX_CAMERA_BOOTSTRAP_ATTEMPTS);
    assert!(
        candidate
            .fit_ids
            .iter()
            .all(|id| partition.fit.iter().any(|pair| pair.id == *id))
    );
    for (group, evidence) in [
        (&partition.ranking, &candidate.ranking),
        (&partition.confirmation, &candidate.confirmation),
    ] {
        let mut ids: Vec<_> = group.iter().map(|pair| pair.id).collect();
        ids.sort_unstable();
        assert_eq!(
            evidence.rows.iter().map(|row| row.id).collect::<Vec<_>>(),
            ids
        );
        assert_eq!(evidence.accepted, group.len());
        assert!(evidence.accepted_cells.into_iter().all(|cells| cells >= 3));
    }
    for (actual, expected) in candidate.solution.position_m.into_iter().zip(CENTER) {
        assert!(
            (actual - expected).abs() < 0.02,
            "position {actual} vs {expected} m"
        );
    }
    for (actual, expected) in candidate.solution.rotation_deg.into_iter().zip(ANGLES) {
        assert!(
            (actual - expected).abs() < 0.2,
            "rotation {actual} vs {expected} deg"
        );
    }
}
