use fluxen::algorithms::{
    MotionError,
    PlanarDirection::{CurrentToReference, ReferenceToCurrent},
    PlanarFit, PlanarFitError, PlanarPair, ProjectiveWarp,
};

const INLIERS: &[u64] = &[0, 2, 3, 4, 6, 7, 8, 10, 11];
const EXTENT: [u32; 2] = [97, 81];

fn pair(id: u64, reference: [f64; 2], current: [f64; 2]) -> PlanarPair {
    PlanarPair {
        id,
        reference,
        current,
    }
}

fn original() -> Vec<PlanarPair> {
    vec![
        pair(9, [57., 47.], [4., 74.]),
        pair(2, [72., 56.], [74., 380. / 7.]),
        pair(0, [24., 24.], [26., 420. / 19.]),
        pair(5, [58., 31.], [83., 3.]),
        pair(10, [65., 27.], [4798. / 71., 1880. / 71.]),
        pair(3, [24., 56.], [26., 1060. / 19.]),
        pair(7, [28., 45.], [3494. / 115., 1016. / 23.]),
        pair(11, [39., 44.], [6602. / 157., 6760. / 157.]),
        pair(1, [72., 24.], [9., 68.]),
        pair(6, [62., 53.], [842. / 13., 12760. / 247.]),
        pair(4, [36., 33.], [506. / 13., 1240. / 39.]),
        pair(8, [49., 50.], [25106. / 481., 23560. / 481.]),
    ]
}

fn reverse_direction(pairs: &[PlanarPair]) -> Vec<PlanarPair> {
    pairs
        .iter()
        .map(|p| pair(p.id, p.current, p.reference))
        .collect()
}

fn check_support(pairs: &[PlanarPair], expected: &[u64]) -> PlanarFit {
    let fit = PlanarFit::estimate(pairs, 0.25).unwrap();
    let rows = fit.residuals();
    let mut ids: Vec<_> = pairs.iter().map(|p| p.id).collect();
    ids.sort_unstable();
    assert!(rows.iter().map(|r| r.id).eq(ids));
    assert_eq!(fit.inlier_count(), expected.len());
    let actual: Vec<_> = rows.iter().filter(|r| r.inlier).map(|r| r.id).collect();
    assert_eq!(actual, expected);
    for r in rows {
        assert_eq!(
            r.inlier,
            r.forward_px <= 0.25 && r.inverse_px <= 0.25,
            "ID {}",
            r.id
        );
    }
    fit
}

fn check_center(warp: ProjectiveWarp, [x, y]: [f32; 2], [u, v]: [f32; 2], limit: f32) {
    let [a, b, c, d, e, f, g, h, i] = warp.matrix;
    let z = g * x + h * y + i;
    let dx = (a * x + b * y + c) / z - u;
    let dy = (d * x + e * y + f) / z - v;
    assert!(dx.hypot(dy) <= limit, "holdout delta [{dx}, {dy}] px");
}

#[test]
fn exact_motion_rejects_three_outliers_and_rescores_edited_pairs() {
    let mut pairs = original();
    let fit = check_support(&pairs, INLIERS);
    // Squared transfer errors from the independent integer homographies.
    for r in fit.residuals() {
        let (forward, inverse): (f64, f64) = match r.id {
            1 => (2724409. / 441., 39221914489. / 6786025.),
            5 => (73549834. / 60025., 810989876. / 555025.),
            9 => (104351624. / 26569., 5765190489. / 1729225.),
            _ => (0., 0.),
        };
        assert!(
            (r.forward_px - forward.sqrt()).abs() < 1e-8,
            "forward ID {}",
            r.id
        );
        assert!(
            (r.inverse_px - inverse.sqrt()).abs() < 1e-8,
            "inverse ID {}",
            r.id
        );
    }
    pairs.retain(|p| !matches!(p.id, 0 | 4 | 6));
    pairs.iter_mut().find(|p| p.id == 1).unwrap().current = [74., 500. / 21.];
    let edited = check_support(&pairs, &[1, 2, 3, 7, 8, 10, 11]);
    for result in [fit, edited] {
        let warp = result.warp(CurrentToReference, EXTENT).unwrap();
        check_center(warp, [51.2, 39.], [48., 40.], 0.0001);
    }
}

#[test]
fn measured_support_and_distances_survive_permutation_and_reversal() {
    // Twelve measured frame-two positions on a 4x3 grid, including three unrelated lights.
    let current = [
        [12.375, 10.8125],
        [32., 18.],
        [62.875, 13.65625],
        [84.609375, 14.875],
        [12.375, 38.90625],
        [32., 44.],
        [62.875, 39.03125],
        [84.609375, 39.078125],
        [12.375, 67.03125],
        [32., 70.],
        [62.875, 64.390625],
        [84.609375, 63.265625],
    ];
    let mut pairs = current
        .into_iter()
        .enumerate()
        .map(|(i, q)| {
            let p = [12. + 24. * (i % 4) as f64, 14. + 26. * (i / 4) as f64];
            pair(i as u64, p, q)
        })
        .collect::<Vec<_>>();
    let fit = check_support(&pairs, INLIERS);
    pairs.rotate_left(5);
    pairs.reverse();
    let shuffled = check_support(&pairs, INLIERS);
    let reversed = check_support(&reverse_direction(&pairs), INLIERS);
    for ((a, b), c) in fit
        .residuals()
        .iter()
        .zip(shuffled.residuals())
        .zip(reversed.residuals())
    {
        assert_eq!(a.forward_px.to_bits(), b.forward_px.to_bits());
        assert_eq!(a.inverse_px.to_bits(), b.inverse_px.to_bits());
        assert!(
            (a.forward_px - c.inverse_px).abs() < 1e-8,
            "forward ID {}",
            a.id
        );
        assert!(
            (a.inverse_px - c.forward_px).abs() < 1e-8,
            "inverse ID {}",
            a.id
        );
    }
    // Exact four-pair enumeration gives minimax seed 0,2,8,11 and holdout errors below 0.00466 px.
    let worst = fit
        .residuals()
        .iter()
        .filter(|r| r.inlier)
        .map(|r| r.forward_px.max(r.inverse_px))
        .fold(0., f64::max);
    assert!((worst - 0.015064233850275).abs() < 1e-8, "worst {worst} px");
    check_center(
        fit.warp(ReferenceToCurrent, EXTENT).unwrap(),
        [48., 40.],
        [51.2, 39.],
        0.005,
    );
    check_center(
        fit.warp(CurrentToReference, EXTENT).unwrap(),
        [51.2, 39.],
        [48., 40.],
        0.005,
    );
}

#[test]
fn competing_six_point_translations_are_ambiguous_in_either_direction() {
    let mut pairs: Vec<_> = (0..12)
        .map(|i| {
            let n = i as f64;
            let (x, y) = (12. + 6. * n, 12. + n * (n - 1.) / 2.);
            let (dx, dy) = if i % 2 == 0 { (3., -2.) } else { (-4., 3.) };
            pair(101 + 17 * i, [x, y], [x + dx, y + dy])
        })
        .collect();
    for _ in 0..2 {
        for input in [&pairs, &reverse_direction(&pairs)] {
            assert!(matches!(
                PlanarFit::estimate(input, 0.25),
                Err(PlanarFitError::Ambiguous)
            ));
        }
        pairs.reverse();
    }
}

#[test]
fn interior_fourth_point_and_signed_indices_form_a_valid_frame() {
    let pairs = [[-8., -8.], [24., -8.], [0., 0.], [-8., 24.]]
        .into_iter()
        .enumerate()
        .map(|(id, [x, y])| pair(id as u64, [x, y], [x + 3., y - 2.]))
        .collect::<Vec<_>>();
    let fit = check_support(&pairs, &[0, 1, 2, 3]);
    check_center(
        fit.warp(ReferenceToCurrent, EXTENT).unwrap(),
        [8., 9.],
        [11., 7.],
        0.0001,
    );
}

#[test]
fn sampling_safety_depends_on_direction_and_raster_after_fitting() {
    // The forward pole is x=90. The inverse has a pole at x=6.
    let pairs = [
        pair(0, [24., 24.], [126. / 11., 1288. / 33.]),
        pair(1, [72., 24.], [26., 328. / 9.]),
        pair(2, [72., 56.], [26., 392. / 9.]),
        pair(3, [24., 56.], [126. / 11., 1352. / 33.]),
        pair(4, [40., 33.], [66. / 5., 986. / 25.]),
        pair(5, [60., 47.], [18., 614. / 15.]),
    ];
    let fit = check_support(&pairs, &[0, 1, 2, 3, 4, 5]);
    for (direction, size) in [
        (ReferenceToCurrent, EXTENT),
        (CurrentToReference, EXTENT),
        (CurrentToReference, [81, 81]),
        (ReferenceToCurrent, [0, 81]),
    ] {
        assert_eq!(
            fit.warp(direction, size),
            Err(MotionError::InvalidTransform)
        );
    }
    let allowed = fit.warp(ReferenceToCurrent, [81, 81]).unwrap();
    check_center(allowed, [80., 40.], [42., 40.], 0.0001);
}

#[test]
fn invalid_observations_and_thresholds_return_specific_errors() {
    use PlanarFitError::{
        Degenerate, DuplicateId, InsufficientPairs, InvalidPoint, InvalidThreshold,
    };
    let mut pairs = vec![
        pair(1, [0., 0.], [0., 0.]),
        pair(2, [1., 0.], [1., 0.]),
        pair(3, [1., 1.], [1., 1.]),
        pair(4, [0., 1.], [0., 1.]),
    ];
    let error = |input: &[PlanarPair], t| PlanarFit::estimate(input, t).err();
    assert_eq!(error(&pairs[..3], 0.25), Some(InsufficientPairs));
    for threshold in [-1., 0., f64::NAN, f64::INFINITY] {
        assert_eq!(error(&pairs, threshold), Some(InvalidThreshold));
    }
    pairs.push(pair(1, [2., 2.], [2., 2.]));
    assert_eq!(error(&pairs, 0.25), Some(DuplicateId));
    pairs[4] = pair(5, [-0., 0.], [0., -0.]);
    assert_eq!(error(&pairs, 0.25), Some(InvalidPoint));
    for x in [f64::NAN, f64::NEG_INFINITY, -16_777_217., 16_777_217.] {
        pairs[4] = pair(5, [2., 2.], [x, 3.]);
        assert_eq!(error(&pairs, 0.25), Some(InvalidPoint));
        assert_eq!(error(&reverse_direction(&pairs), 0.25), Some(InvalidPoint));
    }
    let line = (0..8)
        .map(|i| {
            let p = [20. + i as f64, 31. + 2. * i as f64];
            pair(i, p, p)
        })
        .collect::<Vec<_>>();
    assert_eq!(error(&line, 0.25), Some(Degenerate));
}

#[test]
fn exact_coordinate_limit_is_valid_and_one_sided_collisions_still_get_diagnostics() {
    let limit = 16_777_216.;
    let corners = [[0., 0.], [limit, 0.], [limit, -limit], [0., -limit]];
    let identity = corners
        .into_iter()
        .enumerate()
        .map(|(id, p)| pair(id as u64, p, p))
        .collect::<Vec<_>>();
    check_support(&identity, &[0, 1, 2, 3]);

    let mut pairs = original();
    pairs.push(pair(100, [24., 24.], [80., 80.]));
    check_support(&pairs, INLIERS);
    check_support(&reverse_direction(&pairs), INLIERS);
}

#[test]
fn full_id_mask_accepts_32_points_but_rejects_one_more() {
    let mut pairs: Vec<_> = (0..30)
        .map(|i| {
            let p = [i as f64, 0.];
            pair(i, p, p)
        })
        .collect();
    pairs.push(pair(30, [0., 20.], [0., 20.]));
    pairs.push(pair(u64::MAX, [29., 20.], [29., 20.]));
    let full = PlanarFit::estimate(&pairs, 0.25).unwrap();
    assert_eq!(full.inlier_count(), 32);
    assert_eq!(full.residuals().last().unwrap().id, u64::MAX);
    pairs.push(pair(31, [15., 10.], [15., 10.]));
    assert!(matches!(
        PlanarFit::estimate(&pairs, 0.25),
        Err(PlanarFitError::TooManyPairs)
    ));
}
