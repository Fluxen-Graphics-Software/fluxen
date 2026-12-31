//! Independent screen-axis witnesses for a frozen orthographic camera.
use fluxen::algorithms::{
    scene::{Card, Transform3D, inspection::card_corners},
    viewer::{FreeCamera, SceneSeed, gizmo::axis_translation},
};

const PANEL: [f32; 4] = [10., 20., 410., 220.];
const PRESS: [f32; 2] = [200., 100.];

fn camera() -> FreeCamera {
    FreeCamera::from_scene(&SceneSeed::new([3., -4., 5.], 2.).unwrap()).unwrap()
}

// Analytic axes of the documented default yaw and pitch. The short side
// is 200 logical points, so two meters span 100 points in this fixture.
fn basis() -> [[f64; 3]; 3] {
    let (sy, cy) = 0.65_f64.sin_cos();
    let (sp, cp) = 0.4_f64.sin_cos();
    [
        [cy, 0., -sy],
        [sp * sy, -cp, sp * cy],
        [cp * sy, sp, cp * cy],
    ]
}

fn close(actual: [f64; 3], expected: [f64; 3]) {
    for (i, (a, b)) in actual.into_iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= 2e-6,
            "axis {i}: actual={actual:?}, expected={expected:?}"
        );
    }
}

#[test]
fn sideways_motion_is_removed_and_axis_sign_does_not_change_the_constraint() {
    let view = camera();
    let [right, down, _] = basis();
    let end = [275., 80.];
    for factor in [1., -3., 1e-300, 1e300] {
        let axis = right.map(|v| v * factor);
        let delta = axis_translation(&view, PANEL, axis, PRESS, end).unwrap();
        close(delta, right.map(|v| 1.5 * v));
        close(
            axis_translation(&view, PANEL, axis, end, PRESS).unwrap(),
            delta.map(|v| -v),
        );
    }
    close(
        axis_translation(&view, PANEL, down, PRESS, end).unwrap(),
        down.map(|v| -0.4 * v),
    );
    assert_eq!(
        axis_translation(&view, PANEL, [0., 1., 0.], PRESS, [300., PRESS[1]]),
        Some([0.; 3]),
    );
    assert_eq!(view, camera());
}

#[test]
fn projected_world_y_uses_foreshortening_and_the_short_viewport_dimension() {
    let view = camera();
    let up = [0., 1., 0.];
    let end = [330., 54.];
    let expected = 46. / (50. * 0.4_f64.cos());
    close(
        axis_translation(&view, PANEL, up, PRESS, end).unwrap(),
        [0., expected, 0.],
    );
    let tall = [150., 20., 350., 520.];
    close(
        axis_translation(&view, tall, up, PRESS, end).unwrap(),
        [0., expected, 0.],
    );
    let zoom = view.dolly(PANEL, PRESS, 2.).unwrap();
    close(
        axis_translation(&zoom, PANEL, up, PRESS, end).unwrap(),
        [0., expected / 2., 0.],
    );
    let moved = view.pan(PANEL, [73., 51.]).unwrap();
    close(
        axis_translation(&moved, PANEL, up, PRESS, end).unwrap(),
        [0., expected, 0.],
    );
}

#[test]
fn view_parallel_and_nearly_parallel_axes_are_rejected_without_a_jump() {
    let view = camera();
    let [right, _, normal] = basis();
    let end = [201., 100.];
    for tilt in [0., 0.01, -0.03] {
        let axis = std::array::from_fn(|i| normal[i] + tilt * right[i]);
        assert!(axis_translation(&view, PANEL, axis, PRESS, end).is_none());
    }
    let tilt = 0.05;
    let axis = std::array::from_fn(|i| normal[i] + tilt * right[i]);
    // A one-point lateral displacement requires 0.02 m in the view plane.
    close(
        axis_translation(&view, PANEL, axis, PRESS, end).unwrap(),
        axis.map(|v| v * 0.02 / tilt),
    );
}

#[test]
fn invalid_drag_inputs_fail_closed_and_screen_edges_are_inclusive() {
    let view = camera();
    let axis = [0., 1., 0.];
    for invalid in [[0.; 3], [f64::NAN, 1., 0.], [0., 0., f64::INFINITY]] {
        assert!(axis_translation(&view, PANEL, invalid, PRESS, PRESS).is_none());
    }
    for point in [
        [9., 100.],
        [200., 221.],
        [f32::NAN, 100.],
        [200., f32::INFINITY],
    ] {
        assert!(axis_translation(&view, PANEL, axis, point, PRESS).is_none());
        assert!(axis_translation(&view, PANEL, axis, PRESS, point).is_none());
    }
    for bounds in [
        [10., 20., 10., 220.],
        [410., 20., 10., 220.],
        [0., 0., f32::MAX, f32::NAN],
    ] {
        assert!(axis_translation(&view, bounds, axis, PRESS, PRESS).is_none());
    }
    assert!(axis_translation(&view, PANEL, axis, [10., 20.], [410., 220.]).is_some());
    let extreme = FreeCamera::from_scene(&SceneSeed::new([0.; 3], f64::MAX).unwrap()).unwrap();
    assert!(axis_translation(&extreme, PANEL, axis, [10., 20.], [410., 220.]).is_none());
}

#[test]
fn orbit_changes_the_axis_projection_without_changing_world_units() {
    let view = camera().orbit([20., -10.]).unwrap();
    let yaw = 0.65_f64 + 0.24;
    let pitch = 0.4_f64 - 0.12;
    let projected = [yaw.cos(), pitch.sin() * yaw.sin()];
    let end = [
        PRESS[0] + (50. * projected[0]) as f32,
        PRESS[1] + (50. * projected[1]) as f32,
    ];
    close(
        axis_translation(&view, PANEL, [1., 0., 0.], PRESS, end).unwrap(),
        [1., 0., 0.],
    );
}

fn authored() -> Transform3D {
    Transform3D {
        translation_m: [-0., 0.25, -4.6],
        rotation_deg: [0., 0., 90.],
        scale: [2., 0.5, 1.],
    }
}

#[test]
fn world_y_drag_preserves_authored_basis_and_translates_actual_card_corners() {
    let original = authored();
    let delta = axis_translation(&camera(), PANEL, [0., 1., 0.], PRESS, [330., 54.]).unwrap();
    let expected = 46. / (50. * 0.4_f64.cos());
    close(delta, [0., expected, 0.]);
    let moved = original.translated(delta).unwrap();
    assert_eq!(moved.rotation_deg, original.rotation_deg);
    assert_eq!(moved.scale, original.scale);
    assert_eq!(moved.translation_m[0].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(moved.translation_m[1], (0.25 + expected) as f32);
    assert_eq!(moved.translation_m[2], original.translation_m[2]);

    let corners = card_corners(Card {
        size_m: [2., 2.],
        transforms: &[moved],
    })
    .unwrap();
    let center_y = f64::from((0.25 + expected) as f32);
    let world_z = f64::from(-4.6_f32);
    for (actual, known) in corners.into_iter().zip([
        [-0.5, center_y - 2., world_z],
        [-0.5, center_y + 2., world_z],
        [0.5, center_y + 2., world_z],
        [0.5, center_y - 2., world_z],
    ]) {
        close(actual, known);
    }
}

#[test]
fn authored_limits_are_checked_before_the_f32_rounding() {
    let transform = Transform3D {
        translation_m: [9999., -9999., -0.],
        ..authored()
    };
    let moved = transform.translated([1., -1., 0.]).unwrap();
    assert_eq!(moved.translation_m, [10000., -10000., -0.]);
    assert_eq!(moved.translation_m[2].to_bits(), (-0.0_f32).to_bits());
    let over = 1. + 1. / 65536.;
    assert_eq!((9999. + over) as f32, 10000.);
    assert!(transform.translated([over, 0., 0.]).is_none());
    assert!(transform.translated([0., -over, 0.]).is_none());
    for invalid in [f64::MAX, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(transform.translated([0., 0., invalid]).is_none());
    }
    let invalid = Transform3D {
        scale: [1., 0., 1.],
        ..authored()
    };
    assert!(invalid.translated([0.; 3]).is_none());
    let unchanged = transform.translated([-0.; 3]).unwrap();
    assert_eq!(
        unchanged.translation_m.map(f32::to_bits),
        transform.translation_m.map(f32::to_bits)
    );
}
