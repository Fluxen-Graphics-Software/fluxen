//! World-space inspection geometry through the public scene facade.
use fluxen::algorithms::scene::{
    Camera, Card, Error, RenderSettings, Sampling, SolveCalibration, SolveLens, Texture,
    Transform3D,
    inspection::{camera_frustum, card_corners},
    prepare, shade,
};

fn camera() -> Camera {
    Camera {
        position_m: [2., -3., 5.],
        rotation_deg: [0.; 3],
        aperture_mm: 36.,
        focal_mm: 18.,
        near_m: 0.1,
        far_m: 20.,
    }
}

fn identity() -> Transform3D {
    Transform3D {
        translation_m: [0.; 3],
        rotation_deg: [0.; 3],
        scale: [1.; 3],
    }
}

fn card(transforms: &[Transform3D]) -> Card<'_> {
    Card {
        size_m: [2., 4.],
        transforms,
    }
}

#[test]
fn frustum_uses_sensor_edges_and_camera_depth_in_world_meters() {
    let extent = [4, 2];
    assert_eq!(
        camera_frustum(camera(), extent, 4.).unwrap(),
        [[-2., -1., 1.], [6., -1., 1.], [6., -5., 1.], [-2., -5., 1.],]
    );
    let mut rotated = camera();
    rotated.rotation_deg = [90., 90., 90.];
    // X then Y then Z quarter turns map [x,y,z] to [z,y,-x].
    assert_eq!(
        camera_frustum(rotated, extent, 4.).unwrap(),
        [
            [-2., -1., 9.],
            [-2., -1., 1.],
            [-2., -5., 1.],
            [-2., -5., 9.],
        ]
    );
    // The section is diagnostic geometry, even outside the render clip interval.
    assert_eq!(
        camera_frustum(camera(), extent, 32.).unwrap()[0],
        [-30., 13., -27.]
    );
    assert_eq!(
        camera_frustum(camera(), extent, 0.0625).unwrap()[2],
        [2.0625, -3.03125, 4.9375]
    );
}

#[test]
fn calibrated_frustum_uses_the_measured_aspect_and_focal_length() {
    let extent = [801, 401];
    let optics = SolveCalibration::new(extent, 400.5, SolveLens::Unspecified).unwrap();
    let camera = optics.camera([0.; 3], [0.; 3]).unwrap();
    assert_eq!(camera.focal_mm, 18.);
    let corners = camera_frustum(camera, extent, 801.).unwrap();
    let expected = [
        [-801., 401., -801.],
        [801., 401., -801.],
        [801., -401., -801.],
        [-801., -401., -801.],
    ];
    for (corner, truth) in corners.into_iter().zip(expected) {
        for axis in 0..3 {
            assert!((corner[axis] - truth[axis]).abs() <= 1e-12);
        }
    }
}

#[test]
fn card_corners_keep_local_uv_order_through_the_outer_transform() {
    assert_eq!(
        card_corners(card(&[])).unwrap(),
        [[-1., 2., 0.], [1., 2., 0.], [1., -2., 0.], [-1., -2., 0.],]
    );
    let transforms = [
        Transform3D {
            scale: [2., 0.5, 1.],
            rotation_deg: [0., 0., 90.],
            translation_m: [3., 0., -5.],
        },
        Transform3D {
            scale: [1., 2., 1.],
            rotation_deg: [0., 90., 0.],
            translation_m: [1., 2., 3.],
        },
    ];
    assert_eq!(
        card_corners(card(&transforms)).unwrap(),
        [
            [-4., -2., 1.],
            [-4., 6., 1.],
            [-4., 6., -1.],
            [-4., -2., -1.],
        ]
    );
    let back = [Transform3D {
        rotation_deg: [0., 180., 0.],
        ..identity()
    }];
    assert_eq!(card_corners(card(&back)).unwrap()[0], [1., 2., 0.]);
}

#[test]
fn a_gate_sized_card_has_the_same_world_edges_and_covers_every_sample() {
    let transforms = [Transform3D {
        translation_m: [2., -3., 1.],
        ..identity()
    }];
    let card = Card {
        size_m: [8., 4.],
        transforms: &transforms,
    };
    let settings = RenderSettings {
        width: 4,
        height: 2,
        sampling: Sampling::Center,
    };
    assert_eq!(
        card_corners(card).unwrap(),
        camera_frustum(camera(), [4, 2], 4.).unwrap()
    );
    let scene = prepare(camera(), settings, &[card]).unwrap();
    let pixel = [33, 90, 127, 255];
    let texture = Texture {
        width: 1,
        height: 1,
        rgba: &[pixel],
    };
    let mut color = [[0; 4]; 8];
    let mut depth = [0.; 8];
    shade(&scene, &[texture], &mut color, &mut depth).unwrap();
    assert_eq!(color, [pixel; 8]);
    assert_eq!(depth, [4.; 8]);
}

#[test]
fn invalid_camera_extent_or_depth_cannot_produce_partial_corners() {
    for extent in [[0, 1], [1, 0], [4097, 1], [1, u32::MAX]] {
        assert_eq!(camera_frustum(camera(), extent, 1.), Err(Error::Extent));
    }
    for depth in [0., -0., -1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(camera_frustum(camera(), [4, 2], depth), Err(Error::Camera));
    }
    assert_eq!(
        camera_frustum(camera(), [2, 4], f64::MAX),
        Err(Error::Camera)
    );
    for invalid in [
        Camera {
            focal_mm: 0.,
            ..camera()
        },
        Camera {
            aperture_mm: f32::NAN,
            ..camera()
        },
        Camera {
            rotation_deg: [0., 361., 0.],
            ..camera()
        },
        Camera {
            position_m: [0., f32::INFINITY, 0.],
            ..camera()
        },
        Camera {
            near_m: 20.,
            ..camera()
        },
    ] {
        assert_eq!(camera_frustum(invalid, [4, 2], 1.), Err(Error::Camera));
    }
    assert!(camera_frustum(camera(), [4096, 1], 1.).is_ok());
}

#[test]
fn card_validation_matches_render_limits_and_rejects_collapsed_bases() {
    for size_m in [[0., 1.], [1., f32::NAN], [1., 10001.]] {
        assert_eq!(
            card_corners(Card {
                size_m,
                transforms: &[]
            }),
            Err(Error::Geometry(0))
        );
    }
    for transform in [
        Transform3D {
            scale: [0., 1., 1.],
            ..identity()
        },
        Transform3D {
            translation_m: [0., 0., f32::INFINITY],
            ..identity()
        },
        Transform3D {
            rotation_deg: [f32::NAN, 0., 0.],
            ..identity()
        },
    ] {
        assert_eq!(card_corners(card(&[transform])), Err(Error::Geometry(0)));
    }
    for scale in [0.001, 1000.] {
        let transforms = [Transform3D {
            scale: [scale; 3],
            ..identity()
        }; 16];
        assert_eq!(card_corners(card(&transforms)), Err(Error::Geometry(0)));
    }
    let transforms = [identity(); 1025];
    assert!(card_corners(card(&transforms[..1024])).is_ok());
    assert_eq!(card_corners(card(&transforms)), Err(Error::Geometry(0)));
}
