//! Geometric witnesses from an independent pinhole projection.

use super::{Pair, ViewPoint, locate, solve};

const EXTENT: [u32; 2] = [1280, 720];
const FOCAL: f64 = 880.;
const CENTER: [f64; 3] = [-0.8, 0.48, 0.36];
const ANGLES: [f64; 3] = [2., -5., 3.];
const THIRD_CENTER: [f64; 3] = [0.53, -0.33, 0.7];
const THIRD_ANGLES: [f64; 3] = [-4., 6., -3.];
const WORLD: [[f64; 3]; 12] = [
    [-1.5, 0.8, -5.5],
    [1.1, -0.5, -6.2],
    [-0.4, -1.2, -8.],
    [2.2, 0.4, -7.1],
    [0.7, 1.5, -9.],
    [-2., -0.8, -6.8],
    [-0.7, 0.3, -4.3],
    [1.5, -1., -8.6],
    [0.5, 0.2, -5.1],
    [-1.8, 1.4, -9.2],
    [0.1, -0.9, -5.6],
    [1.7, 1.2, -6.9],
];

// Project onto the three camera axes explicitly. The columns of the
// local-to-world transform are the camera's right, up and back vectors.
fn project(point: [f64; 3], center: [f64; 3], angles: [f64; 3]) -> [f64; 2] {
    let [(sx, cx), (sy, cy), (sz, cz)] = angles.map(|a| a.to_radians().sin_cos());
    let right = [cz * cy, sz * cy, -sy];
    let up = [cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx];
    let back = [cz * sy * cx + sz * sx, sz * sy * cx - cz * sx, cy * cx];
    let axis = |direction: [f64; 3]| {
        (0..3)
            .map(|i| direction[i] * (point[i] - center[i]))
            .sum::<f64>()
    };
    let depth = -axis(back);
    [
        f64::from(EXTENT[0]) / 2. + FOCAL * axis(right) / depth,
        f64::from(EXTENT[1]) / 2. - FOCAL * axis(up) / depth,
    ]
}

fn observations(world: &[[f64; 3]], center: [f64; 3], angles: [f64; 3]) -> Vec<Pair> {
    world
        .iter()
        .enumerate()
        .map(|(i, &point)| Pair {
            id: 41 + 7 * i as u64,
            first: project(point, [0.; 3], [0.; 3]),
            second: project(point, center, angles),
        })
        .collect()
}

fn close(actual: [f64; 3], expected: [f64; 3], tolerance: f64, label: &str) {
    for axis in 0..3 {
        assert!(
            (actual[axis] - expected[axis]).abs() <= tolerance,
            "{label} axis {axis}: got {actual:?}, expected {expected:?} within {tolerance}"
        );
    }
}

#[test]
fn recovers_signed_pose_and_metric_points_at_both_pair_limits() {
    // The translation has length exactly 1 m. A different supplied baseline
    // scales the entire reconstruction while retaining the same image data.
    for count in [8, 12] {
        let mut pairs = observations(&WORLD[..count], CENTER, ANGLES);
        pairs.reverse();
        let solution = solve(&pairs, EXTENT, FOCAL, 2.5, 0.5).unwrap();
        close(solution.position_m, CENTER.map(|v| v * 2.5), 1e-4, "center");
        close(solution.rotation_deg, ANGLES, 1e-3, "Euler degrees");
        assert_eq!(solution.points.len(), count);
        for (index, world) in WORLD[..count].iter().enumerate() {
            let id = 41 + 7 * index as u64;
            let point = solution.points.iter().find(|p| p.id == id).unwrap();
            assert!(point.inlier, "valid track {id} rejected");
            assert!((0.0..1e-3).contains(&point.error_px), "track {id} residual");
            close(point.world_m, world.map(|v| 2.5 * v), 1e-3, "triangulation");
        }
    }
}

#[test]
fn subpixel_noise_preserves_motion_and_a_false_match_is_identified() {
    let mut pairs = observations(&WORLD, CENTER, ANGLES);
    for (i, pair) in pairs.iter_mut().enumerate() {
        let phase = i as f64;
        pair.first[0] += 0.04 * phase.sin();
        pair.first[1] += 0.04 * (phase * 1.7).cos();
        pair.second[0] += 0.04 * (phase * 2.4).sin();
        pair.second[1] += 0.04 * (phase * 0.8).cos();
    }
    let noisy = solve(&pairs, EXTENT, FOCAL, 1., 1.).unwrap();
    close(noisy.position_m, CENTER, 0.04, "noisy center");
    close(noisy.rotation_deg, ANGLES, 0.5, "noisy orientation");
    assert!(noisy.points.iter().all(|p| p.inlier && p.error_px <= 1.));

    let mut pairs = observations(&WORLD, CENTER, ANGLES);
    pairs[5].second[1] += 65.;
    let solved = solve(&pairs, EXTENT, FOCAL, 1., 1.).unwrap();
    close(solved.position_m, CENTER, 1e-3, "center with outlier");
    assert_eq!(
        solved
            .points
            .iter()
            .filter(|p| !p.inlier)
            .map(|p| p.id)
            .collect::<Vec<_>>(),
        [pairs[5].id]
    );
}

#[test]
fn rejects_insufficient_support_duplicates_and_invalid_calibration() {
    let mut pairs = observations(&WORLD, CENTER, ANGLES);
    assert!(solve(&pairs[..7], EXTENT, FOCAL, 1., 1.).is_err());
    for (focal, baseline, threshold) in [(0., 1., 1.), (FOCAL, -1., 1.), (FOCAL, 1., f64::NAN)] {
        assert!(solve(&pairs, EXTENT, focal, baseline, threshold).is_err());
    }
    pairs[1].id = pairs[0].id;
    assert!(solve(&pairs, EXTENT, FOCAL, 1., 1.).is_err());
}

#[test]
fn rejects_ambiguous_plane_pure_rotation_and_negligible_parallax() {
    let plane = WORLD.map(|[x, y, _]| [x, y, -7.]);
    for (label, pairs) in [
        ("plane", observations(&plane, CENTER, ANGLES)),
        ("rotation", observations(&WORLD, [0.; 3], ANGLES)),
        (
            "negligible translation",
            observations(&WORLD, [1e-7, 0., 0.], ANGLES),
        ),
    ] {
        assert!(solve(&pairs, EXTENT, FOCAL, 1., 0.5).is_err(), "{label}");
    }
}

fn third_view(world: &[[f64; 3]]) -> Vec<ViewPoint> {
    world
        .iter()
        .enumerate()
        .map(|(i, &world_m)| ViewPoint {
            id: 41 + 7 * i as u64,
            world_m,
            pixel: project(world_m, THIRD_CENTER, THIRD_ANGLES),
        })
        .collect()
}

#[test]
fn locates_third_camera_in_the_landmarks_metric_frame() {
    for count in 6..=12 {
        let mut points = third_view(&WORLD[..count]);
        points.reverse();
        let (center, angles) = locate(&points, EXTENT, FOCAL, 0.5).unwrap();
        close(center, THIRD_CENTER, 1e-4, "third center");
        close(angles, THIRD_ANGLES, 1e-3, "third orientation");
        // Test a point outside the fitted set at every support size.
        let probe = [0.25, -0.48, -6.5];
        let expected = project(probe, THIRD_CENTER, THIRD_ANGLES);
        let actual = project(probe, center, angles);
        let error = (actual[0] - expected[0]).hypot(actual[1] - expected[1]);
        assert!(error < 0.01, "{count} landmarks: held-out error {error} px");
    }
}

#[test]
fn third_camera_tolerates_subpixel_measurement_noise() {
    let mut points = third_view(&WORLD);
    for (i, point) in points.iter_mut().enumerate() {
        let phase = i as f64;
        point.pixel[0] += 0.08 * (phase * 1.3).sin();
        point.pixel[1] += 0.08 * (phase * 2.1).cos();
    }
    let (center, angles) = locate(&points, EXTENT, FOCAL, 0.5).unwrap();
    close(center, THIRD_CENTER, 0.01, "noisy third center");
    close(angles, THIRD_ANGLES, 0.1, "noisy third orientation");
    for point in points {
        let pixel = project(point.world_m, center, angles);
        let error = (pixel[0] - point.pixel[0]).hypot(pixel[1] - point.pixel[1]);
        assert!(
            error < 0.5,
            "landmark {}: reprojection error {error} px",
            point.id
        );
    }
}

#[test]
fn third_camera_rejects_invalid_or_planar_landmark_sets() {
    let mut points = third_view(&WORLD);
    assert!(locate(&points[..5], EXTENT, FOCAL, 0.5).is_err());
    assert!(locate(&points, EXTENT, 0., 0.5).is_err());
    assert!(locate(&points, EXTENT, FOCAL, f64::NAN).is_err());
    points[0].pixel[0] = f64::INFINITY;
    assert!(locate(&points, EXTENT, FOCAL, 0.5).is_err());
    let mut points = third_view(&WORLD);
    points[1].id = points[0].id;
    assert!(locate(&points, EXTENT, FOCAL, 0.5).is_err());
    let plane = WORLD.map(|[x, y, _]| [x, y, -7.]);
    assert!(locate(&third_view(&plane), EXTENT, FOCAL, 0.5).is_err());
}
