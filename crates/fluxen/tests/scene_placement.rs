//! Independent consumer for a three-landmark card placement.
use fluxen::algorithms::scene::{
    Card, Pair, PlacementError, Point, Solution, Transform3D, place_card, solve, valid_card,
    valid_transform,
};

const IDS: [u64; 3] = [91, 17, 43];

fn landmarks(world: [[f64; 3]; 3]) -> Solution {
    let points = [17, 43, 91]
        .into_iter()
        .zip([world[1], world[2], world[0]])
        .map(|(id, world_m)| Point {
            id,
            world_m,
            error_px: 0.1,
            inlier: true,
        })
        .collect();
    Solution {
        position_m: [0.5, 0., 0.],
        rotation_deg: [0.; 3],
        points,
        untriangulated_ids: vec![112],
    }
}

fn close<const N: usize>(actual: [f64; N], expected: [f64; N], tolerance: f64) {
    for (a, b) in actual.into_iter().zip(expected) {
        assert!((a - b).abs() < tolerance, "{actual:?} vs {expected:?}");
    }
}

// Test-only forward oracle. Apply the returned angles to an independent
// local corner. No anchor subtraction, normalization or inverse Euler fit.
fn transform_corner(t: Transform3D, [x, y]: [f64; 2]) -> [f64; 3] {
    let [rx, ry, rz] = t.rotation_deg.map(|a| f64::from(a).to_radians());
    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();
    let a = cy * x + sy * sx * y;
    let b = cx * y;
    let offset = [cz * a - sz * b, sz * a + cz * b, -sy * x + cy * sx * y];
    std::array::from_fn(|axis| f64::from(t.translation_m[axis]) + offset[axis])
}

#[test]
fn held_out_wall_corners_match_in_world_space_and_two_reference_rasters() {
    // The right axis is (0.6, 0.8, 0). Up is (-0.48, 0.36, 0.8).
    // The up hint includes a half-meter horizontal offset and spans two meters.
    let shot = landmarks([[0., 0., -8.], [0.6, 0.8, -8.], [-0.66, 1.12, -6.4]]);
    let transform = place_card(&shot, IDS).unwrap();
    assert!(valid_transform(transform));
    assert_eq!(transform.translation_m, [0., 0., -8.]);
    assert_eq!(transform.scale, [1.; 3]);
    let card = Card {
        size_m: [4., 2.],
        transforms: std::slice::from_ref(&transform),
    };
    assert!(valid_card(card));
    let corners = [[-2., 1.], [2., 1.], [2., -1.], [-2., -1.]];
    let world = [
        [-1.68, -1.24, -7.2],
        [0.72, 1.96, -7.2],
        [1.68, 1.24, -8.8],
        [-0.72, -1.96, -8.8],
    ];
    let first = [
        [312., 394.],
        [552., 74.],
        [617.45454545, 168.54545455],
        [421.09090909, 430.36363636],
    ];
    let second = [
        [262., 394.],
        [502., 74.],
        [576.54545455, 168.54545455],
        [380.18181818, 430.36363636],
    ];
    for i in 0..4 {
        let xyz = transform_corner(transform, corners[i]);
        close(xyz, world[i], 2e-6);
        for (eye_x, expected) in [(0., first[i]), (0.5, second[i])] {
            let depth = -xyz[2];
            let pixel = [
                480. + 720. * (xyz[0] - eye_x) / depth,
                270. - 720. * xyz[1] / depth,
            ];
            close(pixel, expected, 0.0003);
        }
    }
}

#[test]
fn ground_and_both_roll_signs_preserve_handedness_and_metric_size() {
    let ground = landmarks([[0., -1., -5.], [2., -1., -5.], [0., -1., -7.]]);
    let t = place_card(&ground, IDS).unwrap();
    assert_eq!(t.scale, [1.; 3]);
    close(t.rotation_deg.map(f64::from), [-90., 0., 0.], 1e-6);
    close(transform_corner(t, [-2., 1.]), [-2., -1., -6.], 1e-6);
    for sign in [-1., 1.] {
        let wall = landmarks([
            [0., 0., -5.],
            [0.6, sign * 0.8, -5.],
            [-sign * 0.8, 0.6, -5.],
        ]);
        let t = place_card(&wall, IDS).unwrap();
        close(
            t.rotation_deg.map(f64::from),
            [0., 0., sign * 53.13010235],
            1e-5,
        );
        let larger = landmarks([
            [0., 0., -10.],
            [1.2, sign * 1.6, -10.],
            [-sign * 1.6, 1.2, -10.],
        ]);
        let scaled = place_card(&larger, IDS).unwrap();
        assert_eq!(scaled.translation_m, [0., 0., -10.]);
        assert_eq!(scaled.scale, [1.; 3]);
        assert_eq!(scaled.rotation_deg, t.rotation_deg);
    }
}

#[test]
fn both_vertical_right_axes_have_a_deterministic_zero_roll() {
    for sign in [-1., 1.] {
        let center = [-sign, 0., -5.];
        let shot = landmarks([
            center,
            [-sign, 0., -5. - sign],
            [-0.5 * sign, 0.8660254037844386, -5.],
        ]);
        let t = place_card(&shot, IDS).unwrap();
        close(t.rotation_deg.map(f64::from), [30., sign * 90., 0.], 1e-5);
        close(
            transform_corner(t, [1., 1.]),
            [-0.5 * sign, 0.8660254037844386, -5. - sign],
            1e-6,
        );
        let mut near = shot;
        near.points[0].world_m[0] += 1e-7;
        let pose = place_card(&near, IDS).unwrap();
        close(
            transform_corner(pose, [1., 1.]),
            [-0.5 * sign, 0.8660254037844386, -5. - sign],
            2e-6,
        );
    }
}

#[test]
fn invalid_ids_and_unreliable_landmarks_are_never_substituted() {
    let shot = landmarks([[0., 0., -5.], [1., 0., -5.], [0., 1., -5.]]);
    assert_eq!(
        place_card(&shot, [91, 91, 43]).unwrap_err(),
        PlacementError::Duplicate
    );
    for id in [112, 999] {
        assert_eq!(
            place_card(&shot, [91, 17, id]).unwrap_err(),
            PlacementError::Missing(id)
        );
    }
    let mut invalid = shot.clone();
    invalid.points[0].inlier = false;
    assert_eq!(
        place_card(&invalid, IDS).unwrap_err(),
        PlacementError::Rejected(17)
    );
    invalid = shot.clone();
    invalid.points.push(invalid.points[0].clone());
    assert_eq!(
        place_card(&invalid, IDS).unwrap_err(),
        PlacementError::Duplicate
    );
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        invalid = shot.clone();
        invalid.points[1].world_m[0] = x;
        assert_eq!(
            place_card(&invalid, IDS).unwrap_err(),
            PlacementError::Invalid(43)
        );
    }
    assert_eq!(
        place_card(&shot, [91, 43, 17]).unwrap_err(),
        PlacementError::Facing
    );
}

#[test]
fn conditioning_and_facing_are_scale_independent() {
    for size in [0.01, 1., 100.] {
        let center = [0., 0., -5. * size];
        let right = [size, 0., center[2]];
        for up in [
            center,
            right,
            [size, 1e-5 * size, center[2]],
            [0., 1e-8 * size, center[2]],
        ] {
            let shot = landmarks([center, right, up]);
            assert_eq!(
                place_card(&shot, IDS).unwrap_err(),
                PlacementError::Degenerate
            );
        }
        let valid = landmarks([center, right, [size, 0.01 * size, center[2]]]);
        assert!(place_card(&valid, IDS).is_ok());
    }
    let edge_on = landmarks([[0., 0., -5.], [0., 0., -6.], [0., 1., -5.]]);
    assert_eq!(
        place_card(&edge_on, IDS).unwrap_err(),
        PlacementError::Facing
    );
    let outside = landmarks([[10001., 0., -5.], [10002., 0., -5.], [10001., 1., -5.]]);
    assert_eq!(
        place_card(&outside, IDS).unwrap_err(),
        PlacementError::OutsidePose
    );
    let behind = landmarks([[0., 0., 5.], [1., 0., 5.], [0., 1., 5.]]);
    assert_eq!(
        place_card(&behind, IDS).unwrap_err(),
        PlacementError::Invalid(91)
    );
}

#[test]
fn measured_baseline_sets_translation_without_resizing_the_card() {
    // A rectified pair with a measured half-meter horizontal baseline.
    // The other nine points keep the reconstruction nonplanar.
    let world = [
        [0., 0., -8.],
        [0.6, 0.8, -8.],
        [-0.66, 1.12, -6.4],
        [-1.5, 0.8, -5.5],
        [1.1, -0.5, -6.2],
        [-0.4, -1.2, -8.],
        [2.2, 0.4, -7.1],
        [0.7, 1.5, -9.],
        [-2., -0.8, -6.8],
        [-0.7, 0.3, -4.3],
        [1.5, -1., -8.6],
        [1.7, 1.2, -6.9],
    ];
    let pairs: Vec<_> = world
        .into_iter()
        .enumerate()
        .map(|(index, [x, y, z])| {
            let project = |eye: f64| [480. + 720. * (x - eye) / -z, 270. - 720. * y / -z];
            Pair {
                id: index as u64 + 1,
                first: project(0.),
                second: project(0.5),
            }
        })
        .collect();
    for (baseline, depth) in [(0.5, -8.), (1., -16.)] {
        let solution = solve(&pairs, [960, 540], 720., baseline, 0.5).unwrap();
        let t = place_card(&solution, [1, 2, 3]).unwrap();
        close(t.translation_m.map(f64::from), [0., 0., depth], 0.001);
        close(
            t.rotation_deg.map(f64::from),
            [53.13010235, 0., 53.13010235],
            0.01,
        );
        assert_eq!(t.scale, [1.; 3]);
        close(
            transform_corner(t, [-2., 1.]),
            [-1.68, -1.24, depth + 0.8],
            0.002,
        );
    }
}
