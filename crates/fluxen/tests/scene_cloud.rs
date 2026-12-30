//! Public camera diagnostic view, independent of the scene renderer.
use fluxen::algorithms::scene::{CloudView, Point, Solution};

fn solution() -> Solution {
    Solution {
        position_m: [2., 0., 0.],
        rotation_deg: [0.; 3],
        points: vec![
            Point {
                id: 4,
                world_m: [1., 0., -4.],
                error_px: 0.1,
                inlier: true,
            },
            Point {
                id: 9,
                world_m: [1e12, 1e12, 1e12],
                error_px: 3.,
                inlier: false,
            },
        ],
        untriangulated_ids: vec![12],
    }
}

#[test]
fn fit_includes_both_cameras_and_only_reliable_points() {
    let mut input = solution();
    let bounds = input.cloud_bounds().unwrap();
    assert_eq!(bounds.center_m(), [1., 0., -2.]);
    assert!((bounds.radius_m() - 5_f64.sqrt()).abs() < 1e-12);
    input.points[1].world_m = [f64::NAN, f64::INFINITY, 0.];
    assert_eq!(input.cloud_bounds(), Some(bounds));
    input.points[1].inlier = true;
    assert!(input.cloud_bounds().is_none());
    input.points.clear();
    let baseline = input.cloud_bounds().unwrap();
    assert_eq!(baseline.center_m(), [1., 0., 0.]);
    assert_eq!(baseline.radius_m(), 1.);
    input.position_m = [0.; 3];
    assert!(input.cloud_bounds().is_none());
    input.position_m = [f64::INFINITY, 0., 0.];
    assert!(input.cloud_bounds().is_none());
}

#[test]
fn finite_extremes_do_not_overflow_the_midpoint_or_squared_norm() {
    let mut input = solution();
    input.points[0].world_m = [f64::MAX, 0., 0.];
    input.position_m = [f64::MAX, 0., 0.];
    let bounds = input.cloud_bounds().unwrap();
    assert_eq!(bounds.center_m(), [f64::MAX * 0.5, 0., 0.]);
    assert_eq!(bounds.radius_m(), f64::MAX * 0.5);
    input.points[0].world_m = [-f64::MAX; 3];
    input.position_m = [f64::MAX; 3];
    assert!(input.cloud_bounds().is_none());
}

#[test]
fn default_view_projects_the_signed_axes_and_world_offsets() {
    let view = CloudView::default();
    assert_eq!(view.angles_rad(), [0.65, 0.4]);
    // Independent axis projections at yaw 0.65 and pitch 0.4 radians,
    // rounded once to f32. Positive projected Y points down.
    let axes = [
        ([1., 0., 0.], [0.7960838, 0.23567069]),
        ([0., 1., 0.], [0., -0.921061]),
        ([0., 0., 1.], [-0.6051864, 0.31000963]),
    ];
    for (axis, expected) in axes {
        assert_eq!(view.project_direction(axis), expected);
    }
    let bounds = solution().cloud_bounds().unwrap();
    assert_eq!(view.project(bounds, bounds.center_m()), [0.; 2]);
    let [x, y] = view.project(bounds, [1., 0., -4.]);
    // Offset is -2 m along Z in a sphere of radius sqrt(5).
    assert!((x - 0.54129516).abs() < 0.000001);
    assert!((y + 0.27728105).abs() < 0.000001);
}

#[test]
fn dragging_wraps_yaw_clamps_pitch_and_ignores_a_nonfinite_pair() {
    let mut view = CloudView::default();
    for delta in [[f32::NAN, 1.], [4., f32::NEG_INFINITY]] {
        view.orbit(delta);
        assert_eq!(view, CloudView::default());
    }
    view.orbit([-100., 100.]);
    let [yaw, pitch] = view.angles_rad();
    assert!((yaw - (std::f64::consts::TAU - 0.55)).abs() < 1e-12);
    assert_eq!(pitch, 1.5);
    view.orbit([8000., -8000.]);
    let [yaw, pitch] = view.angles_rad();
    assert!((0.0..std::f64::consts::TAU).contains(&yaw));
    assert_eq!(pitch, -1.5);
    let bounds = solution().cloud_bounds().unwrap();
    for point in [[0.; 3], [2., 0., 0.], [1., 0., -4.]] {
        let [x, y] = view.project(bounds, point);
        assert!(x.hypot(y) <= 1. + f32::EPSILON);
    }
}
