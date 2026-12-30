//! Independent public witnesses for card-local and camera-projected sampling.
use fluxen::algorithms::scene::{
    Camera, Card, Error, RenderSettings, Sampling, Texture, Transform3D, prepare,
    prepare_projected, shade,
};

fn view() -> Camera {
    Camera {
        position_m: [0.; 3],
        rotation_deg: [0.; 3],
        aperture_mm: 7.,
        focal_mm: 4.,
        near_m: 1.,
        far_m: 8.,
    }
}

fn projector() -> Camera {
    Camera {
        position_m: [-1., 1., 0.],
        aperture_mm: 9.,
        ..view()
    }
}

fn settings() -> RenderSettings {
    RenderSettings {
        width: 7,
        height: 5,
        sampling: Sampling::Center,
    }
}

fn image() -> [[u8; 4]; 63] {
    std::array::from_fn(|i| {
        let x = (i % 9) as u8;
        let y = (i / 9) as u8;
        [10 * x, 20 * y, 100 + x + y, 255]
    })
}

fn render(
    view: Camera,
    projector: Camera,
    transform: Transform3D,
    size_m: [f32; 2],
) -> ([[u8; 4]; 35], [f32; 35]) {
    let transforms = [transform];
    let card = Card {
        size_m,
        transforms: &transforms,
    };
    let scene = prepare_projected(view, settings(), &[card], &[Some(projector)]).unwrap();
    let image = image();
    let texture = Texture {
        width: 9,
        height: 7,
        rgba: &image,
    };
    let mut color = [[1; 4]; 35];
    let mut depth = [-1.; 35];
    shade(&scene, &[texture], &mut color, &mut depth).unwrap();
    (color, depth)
}

fn receiver() -> Transform3D {
    Transform3D {
        translation_m: [0., 0., -4.],
        rotation_deg: [0.; 3],
        scale: [1.; 3],
    }
}

#[test]
fn fixed_projector_tracks_world_points_across_a_moving_view() {
    let size = [5., 3.];
    let (color, depth) = render(view(), projector(), receiver(), size);
    let mut moved = view();
    moved.position_m[0] = 1.;
    let (shifted, shifted_depth) = render(moved, projector(), receiver(), size);
    for (index, expected) in [
        (8, [30, 60, 106, 255]),
        (12, [70, 60, 110, 255]),
        (22, [30, 100, 108, 255]),
        (26, [70, 100, 112, 255]),
    ] {
        assert_eq!((color[index], depth[index]), (expected, 4.));
        assert_eq!(
            (shifted[index - 1], shifted_depth[index - 1]),
            (expected, 4.)
        );
    }
    assert_eq!((color[7], depth[7]), ([0; 4], 0.));
    assert_eq!((shifted[12], shifted_depth[12]), ([0; 4], 0.));

    let mut other = projector();
    other.position_m[0] = 0.;
    let (paint, same_depth) = render(view(), other, receiver(), size);
    assert_eq!(same_depth, depth);
    assert_eq!(paint[8], [20, 60, 105, 255]);
    assert_eq!(paint[26], [60, 100, 111, 255]);

    let mut translated = receiver();
    translated.translation_m[0] = 1.;
    let (paint, _) = render(view(), projector(), translated, size);
    assert_eq!(paint[9], [40, 60, 107, 255]);
}

#[test]
fn signed_view_and_projector_rotations_are_independent() {
    let mut rolled = view();
    rolled.rotation_deg[2] = 90.;
    let mut projecting = projector();
    projecting.position_m = [0.; 3];
    projecting.rotation_deg[2] = -90.;
    let (color, depth) = render(rolled, projecting, receiver(), [5., 5.]);
    // View ray (-2, 1) reaches world (-1, -2). The inverse projector
    // rotation maps this to (2, -1), giving source texel (6, 4).
    assert_eq!((color[8], depth[8]), ([60, 80, 110, 255], 4.));
    assert_eq!((color[26], depth[26]), ([20, 40, 104, 255], 4.));

    projecting.rotation_deg[2] = 90.;
    let (same_orientation, _) = render(rolled, projecting, receiver(), [5., 5.]);
    assert_eq!(same_orientation[8], [20, 40, 104, 255]);
}

#[test]
fn tilted_receiver_uses_the_perspective_divide_at_each_hit() {
    let mut tilted = receiver();
    tilted.scale = [2., 1., 1.];
    tilted.rotation_deg[1] = 30.;
    let (color, depth) = render(view(), projector(), tilted, [2., 2.]);
    // The plane is z = -4 - x/sqrt(3). At view offsets -1 and +1,
    // the texture indices are (4 + q, 4 + q) and (6 - q, 4 - q).
    let q = 1. / (4. * 3_f64.sqrt());
    assert_eq!(color[16], [41, 83, 108, 255]);
    assert_eq!(color[17], [50, 80, 109, 255]);
    assert_eq!(color[18], [59, 77, 110, 255]);
    assert_eq!(depth[16], (4. / (1. + q)) as f32);
    assert_eq!(depth[17], 4.);
    assert_eq!(depth[18], (4. / (1. - q)) as f32);
}

#[test]
fn projector_clip_and_footprint_do_not_extend_the_source() {
    let mut camera = projector();
    camera.position_m[0] = -4.5;
    let (color, depth) = render(view(), camera, receiver(), [5., 3.]);
    assert_eq!((color[17], depth[17]), ([0; 4], 0.));
    assert_eq!((color[16], depth[16]), ([75, 80, 112, 255], 4.));

    camera.position_m[0] = 4.5;
    let (color, depth) = render(view(), camera, receiver(), [5., 3.]);
    assert_eq!((color[17], depth[17]), ([0, 80, 104, 255], 4.));
    assert_eq!((color[16], depth[16]), ([0; 4], 0.));

    camera = projector();
    camera.near_m = 4.;
    let (_, depth) = render(view(), camera, receiver(), [5., 3.]);
    assert_eq!(depth[17], 4.);
    camera.near_m = 1.;
    camera.far_m = 4.;
    let (color, depth) = render(view(), camera, receiver(), [5., 3.]);
    assert_eq!((color[17], depth[17]), ([0; 4], 0.));
    camera.far_m = 8.;
    camera.position_m[2] = -5.;
    let (color, depth) = render(view(), camera, receiver(), [5., 3.]);
    assert_eq!((color[17], depth[17]), ([0; 4], 0.));
}

#[test]
fn mixed_layers_keep_view_depth_and_skip_transparent_projected_texels() {
    let front = [receiver()];
    let mut rear = receiver();
    rear.translation_m[2] = -6.;
    let rear = [rear];
    let cards = [
        Card {
            size_m: [5., 3.],
            transforms: &front,
        },
        Card {
            size_m: [9., 7.],
            transforms: &rear,
        },
    ];
    let mut projected = projector();
    projected.position_m[2] = 1.;
    projected.aperture_mm = 9.;
    projected.focal_mm = 5.;
    let scene = prepare_projected(view(), settings(), &cards, &[Some(projected), None]).unwrap();
    let mut image = image();
    image[4 * 9 + 5] = [255, 0, 0, 0];
    let back = [[0, 0, 255, 255]];
    let textures = [
        Texture {
            width: 9,
            height: 7,
            rgba: &image,
        },
        Texture {
            width: 1,
            height: 1,
            rgba: &back,
        },
    ];
    let mut color = [[0; 4]; 35];
    let mut depth = [0.; 35];
    shade(&scene, &textures, &mut color, &mut depth).unwrap();
    assert_eq!((color[17], depth[17]), (back[0], 6.));
    assert_eq!((color[18], depth[18]), ([60, 80, 110, 255], 4.));
    assert_eq!((color[0], depth[0]), (back[0], 6.));
}

#[test]
fn local_uv_is_preserved_and_invalid_projectors_fail_before_shading() {
    let transforms = [receiver()];
    let cards = [Card {
        size_m: [5., 3.],
        transforms: &transforms,
    }];
    let texture = image();
    let textures = [Texture {
        width: 9,
        height: 7,
        rgba: &texture,
    }];
    let standard = prepare(view(), settings(), &cards).unwrap();
    let unchanged = prepare_projected(view(), settings(), &cards, &[None]).unwrap();
    let render = |scene: &fluxen::algorithms::scene::PreparedScene| {
        let mut color = [[0; 4]; 35];
        let mut depth = [0.; 35];
        shade(scene, &textures, &mut color, &mut depth).unwrap();
        (color, depth)
    };
    assert_eq!(render(&standard), render(&unchanged));
    assert_ne!(render(&standard).0[8], [30, 60, 106, 255]);
    assert_eq!(
        prepare_projected(view(), settings(), &cards, &[]).unwrap_err(),
        Error::ProjectorCount
    );
    let mut invalid = projector();
    invalid.focal_mm = f32::NAN;
    assert_eq!(
        prepare_projected(view(), settings(), &cards, &[Some(invalid)]).unwrap_err(),
        Error::Projector(0)
    );
}
