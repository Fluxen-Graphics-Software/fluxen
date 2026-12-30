//! Public CPU camera orbit contract for authored poses.

use fluxen::algorithms::scene::{Camera, Error, orbit_camera};

fn camera(position_m: [f32; 3], rotation_deg: [f32; 3]) -> Camera {
    Camera {
        position_m,
        rotation_deg,
        aperture_mm: 36.,
        focal_mm: 24.,
        near_m: 0.2,
        far_m: 32.,
    }
}

fn check_position(actual: [f32; 3], expected: [f32; 3]) {
    for axis in 0..3 {
        assert!(
            (actual[axis] - expected[axis]).abs() < 1e-5,
            "axis {axis}: {actual:?} vs {expected:?}"
        );
    }
}

#[test]
fn orbit_preserves_off_axis_framing_and_roll() {
    // The old basis maps (x, y, z) to (z, -y, x).
    // The new basis maps (x, y, z) to (-z, x, -y).
    let before = camera([2., -3., 5.], [90., -90., 90.]);
    let after = orbit_camera(before, [-90., 0.]).unwrap();
    check_position(after.position_m, [-2., 5., -3.]);
    assert_eq!(after.rotation_deg, [-90., 0., 90.]);
    assert_eq!(after.aperture_mm, before.aperture_mm);
    assert_eq!(after.focal_mm, before.focal_mm);
    assert_eq!(after.near_m, before.near_m);
    assert_eq!(after.far_m, before.far_m);
    let restored = orbit_camera(after, [90., -90.]).unwrap();
    check_position(restored.position_m, before.position_m);
}

#[test]
fn orbit_uses_absolute_angles_and_keeps_the_origin_fixed() {
    let initial = camera([0., 0., 3.55], [0.; 3]);
    let halfway = orbit_camera(initial, [0., 45.]).unwrap();
    let final_pose = orbit_camera(halfway, [0., 90.]).unwrap();
    check_position(final_pose.position_m, [3.55, 0., 0.]);
    assert_eq!(final_pose.rotation_deg, [0., 90., 0.]);

    let rolled = camera([0., 0., 5.], [0., 0., 90.]);
    let pitched = orbit_camera(rolled, [30., 0.]).unwrap();
    check_position(pitched.position_m, [2.5, 0., 4.330127]);
    assert_eq!(pitched.rotation_deg, [30., 0., 90.]);

    let centered = camera([0.; 3], [12., 8., -7.]);
    let result = orbit_camera(centered, [-360., 360.]).unwrap();
    assert_eq!(result.position_m, [0.; 3]);
    assert_eq!(result.rotation_deg, [-360., 360., -7.]);
}

#[test]
fn orbit_rejects_invalid_inputs_and_out_of_range_results() {
    let valid = camera([0., 0., 5.], [0.; 3]);
    for angles in [[f32::NAN, 0.], [0., f32::INFINITY], [-361., 0.], [0., 361.]] {
        assert_eq!(orbit_camera(valid, angles).unwrap_err(), Error::Camera);
    }
    for invalid in [
        camera([0., 0., f32::NAN], [0.; 3]),
        camera([0.; 3], [361., 0., 0.]),
        Camera {
            near_m: valid.far_m,
            ..valid
        },
        Camera {
            aperture_mm: 0.,
            ..valid
        },
        Camera {
            focal_mm: 0.,
            ..valid
        },
    ] {
        assert_eq!(orbit_camera(invalid, [0.; 2]).unwrap_err(), Error::Camera);
    }

    let corner = camera([0., 10000., 10000.], [0.; 3]);
    assert_eq!(orbit_camera(corner, [45., 0.]).unwrap_err(), Error::Camera);
    assert!(orbit_camera(corner, [0.; 2]).is_ok());
}
