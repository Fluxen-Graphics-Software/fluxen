//! Public logical-point image navigation and orthographic inspection.
use fluxen::algorithms::{
    RasterMapping,
    scene::CloudView,
    viewer::{FreeCamera, ImageView, SceneSeed},
};

const PANEL: [f32; 4] = [10., 20., 410., 220.];
const CENTER: [f64; 3] = [3., -4., 5.];

fn camera() -> FreeCamera {
    let seed = SceneSeed::new(CENTER, 2.).unwrap();
    FreeCamera::from_scene(&seed).unwrap()
}

fn close(actual: [f32; 2], expected: [f32; 2]) {
    for axis in 0..2 {
        assert!(
            (actual[axis] - expected[axis]).abs() <= 0.0001,
            "screen axis {axis}: {actual:?} != {expected:?}"
        );
    }
}

fn offset(axis: [f64; 3], distance: f64) -> [f64; 3] {
    std::array::from_fn(|i| CENTER[i] + axis[i] * distance)
}

fn world_axes() -> [[f64; 3]; 3] {
    let (sy, cy) = 0.65_f64.sin_cos();
    let (sp, cp) = 0.4_f64.sin_cos();
    [
        [cy, 0., -sy],
        [sp * sy, -cp, sp * cy],
        [cp * sy, sp, cp * cy],
    ]
}

#[test]
fn image_fit_pan_and_resize_preserve_a_normalized_center() {
    let view = ImageView::centered();
    let extent = [400, 100];
    assert_eq!(view.rect(PANEL, extent, 1.), Some([10., 70., 410., 170.]));
    assert_eq!(
        view.rect(PANEL, [100, 400], 1.),
        Some([185., 20., 235., 220.])
    );
    let moved = view.pan(PANEL, extent, 1., [30., -10.]).unwrap();
    assert_eq!(moved.rect(PANEL, extent, 1.), Some([40., 60., 440., 160.]));
    assert_eq!(
        moved.rect([0., 0., 800., 400.], extent, 1.),
        Some([60., 80., 860., 280.])
    );
    assert_eq!(view.rect(PANEL, extent, 1.), Some([10., 70., 410., 170.]));
}

#[test]
fn image_zoom_preserves_the_raster_point_under_an_offset_anchor() {
    let extent = [400, 100];
    let anchor = [110., 95.];
    let view = ImageView::centered();
    let zoomed = view.zoom_at(PANEL, extent, 1., 2., anchor).unwrap();
    let rect = zoomed.rect(PANEL, extent, 2.).unwrap();
    assert_eq!(rect, [-90., 45., 710., 245.]);
    let mapping = RasterMapping::new(extent, rect).unwrap();
    assert_eq!(mapping.project([100., 25.]), Some(anchor));
    assert_eq!(mapping.pixel_at(anchor), Some([100, 25]));
    let restored = zoomed.zoom_at(PANEL, extent, 2., 1., anchor).unwrap();
    assert_eq!(
        restored.rect(PANEL, extent, 1.),
        view.rect(PANEL, extent, 1.)
    );
}

#[test]
fn image_geometry_rejects_invalid_or_unrepresentable_inputs() {
    let view = ImageView::centered();
    for extent in [[0, 1], [1, 0], [1, (1 << 24) + 1]] {
        assert!(view.rect(PANEL, extent, 1.).is_none());
    }
    for zoom in [
        0.,
        -1.,
        f32::INFINITY,
        f32::NAN,
        f32::MAX,
        f32::from_bits(1),
    ] {
        assert!(view.rect(PANEL, [1, 1], zoom).is_none());
    }
    assert!(view.pan(PANEL, [1, 1], 1., [f32::INFINITY, 0.]).is_none());
    assert!(view.pan(PANEL, [1, 1], 1., [f32::MAX, 0.]).is_none());
    assert!(view.zoom_at(PANEL, [1, 1], 1., 2., [0., 0.]).is_none());
    assert!(
        view.zoom_at(PANEL, [1, 1], 1., 2., [f32::NAN, 100.])
            .is_none()
    );
}

#[test]
fn inspection_is_orthographic_and_scales_with_the_shorter_viewport_axis() {
    let view = camera();
    let [right, down, depth] = world_axes();
    assert_eq!(view.project(PANEL, CENTER), Some([210., 120.]));
    close(
        view.project(PANEL, offset(right, 1.)).unwrap(),
        [260., 120.],
    );
    close(view.project(PANEL, offset(down, 1.)).unwrap(), [210., 170.]);
    close(
        view.project(PANEL, offset(depth, 10.)).unwrap(),
        [210., 120.],
    );
    close(
        view.project(PANEL, offset([0., 1., 0.], 1.)).unwrap(),
        [210., 73.94695],
    );
    let tall = [100., 200., 200., 600.];
    close(view.project(tall, offset(right, 1.)).unwrap(), [175., 400.]);
    close(view.project(tall, offset(down, 1.)).unwrap(), [150., 425.]);
}

#[test]
fn free_orbit_keeps_the_pivot_and_fit_preserves_orientation() {
    let view = camera();
    let delta = [24., -12.];
    let turned = view.orbit(delta).unwrap();
    assert_eq!(turned.project(PANEL, CENTER), Some([210., 120.]));
    let mut orientation = CloudView::default();
    orientation.orbit(delta);
    let [x, y] = orientation.project_direction([1., 0., 0.]);
    let point = offset([1., 0., 0.], 1.);
    close(
        turned.project(PANEL, point).unwrap(),
        [210. + 50. * x, 120. + 50. * y],
    );
    let seed = SceneSeed::new(CENTER, 4.).unwrap();
    let refit = turned
        .pan(PANEL, [20., 5.])
        .unwrap()
        .fit(&seed, PANEL)
        .unwrap();
    close(
        refit.project(PANEL, point).unwrap(),
        [210. + 25. * x, 120. + 25. * y],
    );
    assert_eq!(view.project(PANEL, CENTER), Some([210., 120.]));
}

#[test]
fn pan_and_dolly_use_screen_points_and_keep_the_world_anchor_fixed() {
    let view = camera();
    let moved = view.pan(PANEL, [16., -8.]).unwrap();
    close(moved.project(PANEL, CENTER).unwrap(), [226., 112.]);
    let anchor = [260., 120.];
    let point = offset(world_axes()[0], 1.);
    let zoomed = view.dolly(PANEL, anchor, 2.).unwrap();
    close(zoomed.project(PANEL, point).unwrap(), anchor);
    close(zoomed.project(PANEL, CENTER).unwrap(), [160., 120.]);
    let restored = zoomed.dolly(PANEL, anchor, 0.5).unwrap();
    close(restored.project(PANEL, CENTER).unwrap(), [210., 120.]);
    close(restored.project(PANEL, point).unwrap(), anchor);
}

#[test]
fn clipping_distinguishes_hidden_points_from_crossing_segments() {
    let view = camera();
    let [right, down, _] = world_axes();
    let a = offset(right, -8.);
    let b = offset(right, 8.);
    assert!(view.project_clipped(PANEL, a).is_none());
    assert!(view.project_clipped(PANEL, b).is_none());
    close(view.project(PANEL, a).unwrap(), [-190., 120.]);
    let line = view.project_segment(PANEL, a, b).unwrap();
    close(line[0], [10., 120.]);
    close(line[1], [410., 120.]);
    let reversed = view.project_segment(PANEL, b, a).unwrap();
    close(reversed[0], line[1]);
    close(reversed[1], line[0]);
    let below = offset(down, 4.);
    assert!(
        view.project_segment(PANEL, below, offset(down, 6.))
            .is_none()
    );
    assert_eq!(view.project_clipped(PANEL, CENTER), Some([210., 120.]));
    assert_eq!(
        view.project_segment(PANEL, CENTER, CENTER),
        Some([[210., 120.], [210., 120.]])
    );
    let vertical = view
        .project_segment(PANEL, offset(down, -4.), below)
        .unwrap();
    close(vertical[0], [210., 20.]);
    close(vertical[1], [210., 220.]);
}

#[test]
fn finite_distant_endpoints_keep_distinct_viewport_edges_in_both_orders() {
    let view = FreeCamera::from_scene(&SceneSeed::new([0.; 3], 1.).unwrap()).unwrap();
    let panel = [0., 0., 100., 100.];
    let a = [0., 1e18, 0.];
    let b = [0., -1e18, 0.];
    let top = [50., 0.];
    let bottom = [50., 100.];
    assert_eq!(view.project_segment(panel, a, b), Some([top, bottom]));
    assert_eq!(view.project_segment(panel, b, a), Some([bottom, top]));
}

#[test]
fn scene_seed_fits_all_points_and_supports_a_single_marker() {
    let points = [[-2., 0., 1.], [4., 0., 1.], [1., 8., 1.]];
    let seed = SceneSeed::from_points(&points).unwrap();
    assert_eq!(seed.center_m(), [1., 4., 1.]);
    assert_eq!(seed.radius_m(), 5.);
    let view = FreeCamera::from_scene(&seed).unwrap();
    for p in points {
        assert!(view.project_clipped(PANEL, p).is_some());
    }
    let seed = SceneSeed::from_points(&[CENTER]).unwrap();
    assert_eq!(seed.center_m(), CENTER);
    assert_eq!(seed.radius_m(), 1.);
    assert_eq!(SceneSeed::from_points(&[CENTER, CENTER]), Some(seed));
    assert!(SceneSeed::from_points(&[]).is_none());
    assert!(SceneSeed::from_points(&[CENTER, [0., f64::INFINITY, 0.]]).is_none());
    let extreme = SceneSeed::from_points(&[[-f64::MAX, 0., 0.], [f64::MAX, 0., 0.]]).unwrap();
    assert_eq!(extreme.center_m(), [0.; 3]);
    assert_eq!(extreme.radius_m(), f64::MAX);
    let view = FreeCamera::from_scene(&extreme).unwrap();
    assert!(view.project_clipped(PANEL, [f64::MAX, 0., 0.]).is_some());
    assert!(SceneSeed::from_points(&[[-f64::MAX; 3], [f64::MAX; 3]]).is_none());
}

#[test]
fn invalid_bounds_and_gestures_do_not_produce_a_partial_view() {
    let view = camera();
    for radius in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(SceneSeed::new(CENTER, radius).is_none());
    }
    assert!(SceneSeed::new([0., f64::NAN, 0.], 1.).is_none());
    for invalid in [
        [0., 0., 0., 1.],
        [0., 1., 1., 0.],
        [0., 0., f32::INFINITY, 1.],
        [f32::NAN, 0., 1., 1.],
        [-f32::MAX, 0., f32::MAX, 1.],
    ] {
        assert!(ImageView::centered().rect(invalid, [1, 1], 1.).is_none());
        assert!(view.project(invalid, CENTER).is_none());
        assert!(
            view.fit(&SceneSeed::new(CENTER, 1.).unwrap(), invalid)
                .is_none()
        );
    }
    for factor in [0., -1., f32::NAN, f32::INFINITY] {
        assert!(view.dolly(PANEL, [210., 120.], factor).is_none());
    }
    assert!(view.dolly(PANEL, [420., 120.], 2.).is_none());
    assert!(view.dolly(PANEL, [210., 120.], f32::from_bits(1)).is_none());
    assert!(view.dolly(PANEL, [210., 120.], f32::MAX).is_none());
    assert!(view.orbit([1., f32::NAN]).is_none());
    assert!(view.pan(PANEL, [f32::INFINITY, 1.]).is_none());
    assert!(view.project(PANEL, [f64::MAX; 3]).is_none());
    assert!(view.project(PANEL, [0., 0., f64::NAN]).is_none());
    assert!(
        view.project_segment(PANEL, CENTER, [0., f64::NAN, 0.])
            .is_none()
    );
    assert_eq!(view.project(PANEL, CENTER), Some([210., 120.]));
}
