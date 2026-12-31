//! Public orthographic picking and world-grid placement.
use fluxen::algorithms::viewer::{FreeCamera, SceneSeed, WorldRay};

const PANEL: [f32; 4] = [29., 47., 429., 247.];
const PIVOT: [f64; 3] = [3., -4., 5.];

fn camera() -> FreeCamera {
    FreeCamera::from_scene(&SceneSeed::new(PIVOT, 2.).unwrap()).unwrap()
}

#[test]
fn cursor_ray_is_orthographic_and_faces_the_scene() {
    let view = camera();
    assert_eq!(view.pivot_m(), PIVOT);
    assert_eq!(view.radius_m(), 2.);
    let center = view.cursor_ray(PANEL, [229., 147.], 6.).unwrap();
    let right = view.cursor_ray(PANEL, [279., 147.], 6.).unwrap();
    assert_eq!(center.direction(), right.direction());
    let direction = center.direction();
    assert!(direction[0] < 0. && direction[1] < 0. && direction[2] < 0.);
    let hit = center.intersect_plane(PIVOT, [0., 1., 0.]).unwrap();
    assert!((hit.distance_m - 6.).abs() < 1e-12);
    for (actual, expected) in hit.point_m.into_iter().zip(PIVOT) {
        assert!((actual - expected).abs() < 1e-12);
    }
    // The short side spans four meters. A 50-point shift is one meter.
    let a = center.origin_m();
    let b = right.origin_m();
    let length = a
        .into_iter()
        .zip(b)
        .map(|(left, right)| (left - right).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!((length - 1.).abs() < 1e-12);
}

#[test]
fn rotated_panned_and_zoomed_views_round_trip_inside_offset_rectangles() {
    let view = camera()
        .orbit([51., -13.])
        .unwrap()
        .pan(PANEL, [17., -22.])
        .unwrap()
        .dolly(PANEL, [170., 88.], 1.75)
        .unwrap();
    for panel in [PANEL, [100., 32., 260., 441.]] {
        for cursor in [
            [panel[0], panel[1]],
            [panel[2], panel[3]],
            [panel[0] + 30., panel[1] + 20.],
        ] {
            let ray = view.cursor_ray(panel, cursor, 40.).unwrap();
            let hit = ray.intersect_plane(view.pivot_m(), [0., 1., 0.]).unwrap();
            let projected = view.project(panel, hit.point_m).unwrap();
            assert!((projected[0] - cursor[0]).abs() <= 0.0001);
            assert!((projected[1] - cursor[1]).abs() <= 0.0001);
        }
    }
}

#[test]
fn intersections_reject_parallel_behind_and_invalid_inputs() {
    let ray = WorldRay::new([0.5, 3., -0.5], [0., -2., 0.]).unwrap();
    for normal in [[0., 1., 0.], [0., -1e300, 0.], [0., 1e-300, 0.]] {
        let hit = ray.intersect_plane([0.; 3], normal).unwrap();
        assert_eq!(hit.point_m, [0.5, 0., -0.5]);
        assert_eq!(hit.distance_m, 3.);
    }
    for normal in [[0.; 3], [1., 0., 0.], [1., 1e-14, 0.], [0., f64::NAN, 0.]] {
        assert!(ray.intersect_plane([0.; 3], normal).is_none());
    }
    for height in [3., 4., f64::INFINITY, f64::NAN] {
        assert!(
            ray.intersect_plane([0., height, 0.], [0., 1., 0.])
                .is_none()
        );
    }
    assert!(WorldRay::new([0.; 3], [0.; 3]).is_none());
    assert!(WorldRay::new([f64::NAN; 3], [1., 0., 0.]).is_none());
    assert!(WorldRay::new([0.; 3], [0., f64::INFINITY, 0.]).is_none());
}

#[test]
fn invalid_or_outside_cursor_and_zero_distance_do_not_create_rays() {
    let view = camera();
    for point in [
        [28., 100.],
        [229., 248.],
        [f32::NAN, 99.],
        [f32::INFINITY, 100.],
    ] {
        assert!(view.cursor_ray(PANEL, point, 1.).is_none());
    }
    for d in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(view.cursor_ray(PANEL, [229., 147.], d).is_none());
    }
    assert!(view.cursor_ray([0.; 4], [0.; 2], 2.).is_none());
}
