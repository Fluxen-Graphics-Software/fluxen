//! Geometry admission and independent camera correspondence checks.
use fluxen::algorithms::scene::{
    Camera, Card, Pair, RenderSettings, Sampling, Transform3D, prepare, valid_camera,
    valid_camera_pose_and_lens, valid_card, valid_card_count, valid_depth_limits, valid_extent,
    valid_solve_pair_count, valid_transform,
};

fn camera() -> Camera {
    Camera {
        position_m: [-10000., 10000., 0.],
        rotation_deg: [360., -360., 0.],
        aperture_mm: 0.1,
        focal_mm: 1000.,
        near_m: 0.001,
        far_m: 100000.,
    }
}

#[test]
fn camera_and_depth_display_share_clip_limits() {
    let valid = camera();
    assert!(valid_camera(valid));
    for (near_m, far_m) in [
        (0.0009, 1.),
        (1., 1.),
        (2., 1.),
        (1., 100001.),
        (f32::NAN, 1.),
        (0.1, f32::INFINITY),
    ] {
        let bad = Camera {
            near_m,
            far_m,
            ..valid
        };
        assert!(valid_camera_pose_and_lens(bad));
        assert!(!valid_depth_limits(near_m, far_m));
        assert!(!valid_camera(bad));
    }
    for bad in [
        Camera {
            position_m: [10001., 0., 0.],
            ..valid
        },
        Camera {
            rotation_deg: [0., -361., 0.],
            ..valid
        },
        Camera {
            focal_mm: f32::NAN,
            ..valid
        },
        Camera {
            aperture_mm: 0.099,
            ..valid
        },
    ] {
        assert!(!valid_camera_pose_and_lens(bad));
        assert!(!valid_camera(bad));
    }
}

#[test]
fn geometry_guards_agree_with_preparation_at_the_bounds() {
    let card = Card {
        size_m: [0.001, 10000.],
        transforms: &[],
    };
    assert!(valid_card(card));
    let transform = Transform3D {
        translation_m: [-10000., 0., 0.],
        rotation_deg: [360., 0., -360.],
        scale: [0.001, 1., 1000.],
    };
    assert!(valid_transform(transform));
    assert!(!valid_transform(Transform3D {
        scale: [1., 0., 1.],
        ..transform
    }));
    assert!(!valid_transform(Transform3D {
        translation_m: [0., f32::NAN, 0.],
        ..transform
    }));
    assert!(!valid_card(Card {
        size_m: [0.0009, 1.],
        ..card
    }));
    assert!(!valid_card(Card {
        transforms: &[transform; 1025],
        ..card
    }));
    for (count, accepted) in [(0, false), (1, true), (4, true), (5, false)] {
        assert_eq!(valid_card_count(count), accepted);
        let settings = RenderSettings {
            width: 1,
            height: 4096,
            sampling: Sampling::Center,
        };
        assert_eq!(
            prepare(camera(), settings, &vec![card; count]).is_ok(),
            accepted
        );
    }
    for extent in [[1, 4096], [4096, 1], [4096, 4096]] {
        assert!(valid_extent(extent));
    }
    for extent in [[0, 1], [1, 0], [4097, 1], [1, 4097], [u32::MAX; 2]] {
        assert!(!valid_extent(extent));
    }
}

#[test]
fn endpoint_identity_is_independent_of_wiring_order() {
    let a = Pair {
        id: 7,
        first: [0.5, 1.5],
        second: [4.5, 6.5],
    };
    let b = Pair {
        id: 8,
        first: [3.5, 1.5],
        second: [6.5, 4.5],
    };
    for duplicate in [
        Pair { id: a.id, ..b },
        Pair {
            first: a.first,
            ..b
        },
        Pair {
            second: a.second,
            ..b
        },
    ] {
        assert!(a.conflicts_with(duplicate));
        assert!(duplicate.conflicts_with(a));
    }
    assert!(!a.conflicts_with(b));
    assert!(!a.conflicts_with(Pair {
        first: a.second,
        second: a.first,
        ..b
    }));
    assert!(!a.conflicts_with(Pair {
        first: [0.500001, 1.5],
        ..b
    }));
    for (count, accepted) in [(7, false), (8, true), (12, true), (13, false)] {
        assert_eq!(valid_solve_pair_count(count), accepted);
    }
}
