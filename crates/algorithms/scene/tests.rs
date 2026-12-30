use super::*;

const RED: [u8; 4] = [255, 0, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const CLEAR: [u8; 4] = [0; 4];

fn camera() -> Camera {
    Camera {
        position_m: [0.; 3],
        rotation_deg: [0.; 3],
        aperture_mm: 36.,
        focal_mm: 36.,
        near_m: 0.1,
        far_m: 100.,
    }
}

fn pose(z: f32, yaw: f32) -> Transform3D {
    Transform3D {
        translation_m: [0., 0., z],
        rotation_deg: [0., yaw, 0.],
        scale: [1.; 3],
    }
}

fn card(transforms: &[Transform3D]) -> Card<'_> {
    Card {
        size_m: [4., 4.],
        transforms,
    }
}

fn settings(width: u32, height: u32) -> RenderSettings {
    RenderSettings {
        width,
        height,
        sampling: Sampling::Center,
    }
}

fn image(width: u32, height: u32, rgba: &[[u8; 4]]) -> Texture<'_> {
    Texture {
        width,
        height,
        rgba,
    }
}

fn draw(
    camera: Camera,
    size: RenderSettings,
    cards: &[Card<'_>],
    textures: &[Texture<'_>],
) -> (Vec<[u8; 4]>, Vec<f32>) {
    let scene = prepare(camera, size, cards).unwrap();
    let len = (size.width * size.height) as usize;
    let mut color = vec![[42; 4]; len];
    let mut depth = vec![-1.; len];
    shade(&scene, textures, &mut color, &mut depth).unwrap();
    (color, depth)
}

#[test]
fn asymmetric_plate_on_odd_raster_has_one_pixel_border() {
    let mut pixels = vec![[23, 45, 67, 255]; 17 * 13];
    pixels[0] = RED;
    pixels[16] = BLUE;
    pixels[12 * 17] = [4, 5, 6, 70];
    pixels[13 * 17 - 1] = [9, 8, 7, 255];
    let (color, depth) = draw(
        camera(),
        settings(19, 15),
        &[Card {
            size_m: [17., 13.],
            transforms: &[pose(-19., 0.)],
        }],
        &[image(17, 13, &pixels)],
    );
    for y in 0..15 {
        for x in 0..19 {
            let i = y * 19 + x;
            if x == 0 || y == 0 || x == 18 || y == 14 {
                assert_eq!((color[i], depth[i]), (CLEAR, 0.), "border {x},{y}");
            } else {
                assert_eq!(color[i], pixels[(y - 1) * 17 + x - 1], "pixel {x},{y}");
                assert_eq!(depth[i], 19.);
            }
        }
    }
}

#[test]
fn crossing_planes_switch_occlusion_and_a_wins_exact_tie() {
    let (color, depth) = draw(
        camera(),
        settings(5, 3),
        &[card(&[pose(-2., 45.)]), card(&[pose(-2., -45.)])],
        &[image(1, 1, &[RED]), image(1, 1, &[BLUE])],
    );
    for row in color.as_chunks::<5>().0 {
        assert_eq!(*row, [RED, RED, RED, BLUE, BLUE]);
    }
    for row in depth.as_chunks::<5>().0 {
        assert_eq!(*row, [10. / 7., 5. / 3., 2., 5. / 3., 10. / 7.]);
    }
}

#[test]
fn perspective_uv_and_linear_depth_follow_ray_intersections() {
    // At slope +/-1/5 the plane d = 2 + x gives x = 1/2 or -1/3.
    // Two texels interpolate at weight 1/2 + x/sqrt(2).
    let (color, depth) = draw(
        camera(),
        settings(5, 1),
        &[card(&[pose(-2., 45.)])],
        &[image(2, 1, &[[0, 0, 0, 255], [255; 4]])],
    );
    assert_eq!(color[1], [67, 67, 67, 255]);
    assert_eq!(color[3], [218, 218, 218, 255]);
    assert_eq!(depth, [10. / 7., 5. / 3., 2., 2.5, 10. / 3.]);
}

#[test]
fn near_is_inclusive_far_is_exclusive_even_across_the_eye() {
    let mut cam = camera();
    cam.near_m = 2.;
    cam.far_m = 3.;
    let (color, depth) = draw(
        cam,
        settings(5, 1),
        &[Card {
            size_m: [10., 4.],
            transforms: &[pose(-2., 45.)],
        }],
        &[image(1, 1, &[RED])],
    );
    assert_eq!(color, [CLEAR, CLEAR, RED, RED, CLEAR]);
    assert_eq!(depth, [0., 0., 2., 2.5, 0.]);
    for (z, yaw) in [(-3., 0.), (-2., 180.), (-2., 90.), (1., 0.)] {
        let (c, d) = draw(
            cam,
            settings(1, 1),
            &[card(&[pose(z, yaw)])],
            &[image(1, 1, &[RED])],
        );
        assert_eq!((c[0], d[0]), (CLEAR, 0.), "z={z}, yaw={yaw}");
    }
}

#[test]
fn two_translucent_cards_share_one_half_open_edge() {
    let mut left = pose(-3., 0.);
    left.translation_m[0] = -2.;
    let mut right = left;
    right.translation_m[0] = 2.;
    let a = [255, 0, 0, 128];
    let b = [0, 0, 255, 128];
    let (c, d) = draw(
        camera(),
        settings(3, 3),
        &[card(&[left]), card(&[right])],
        &[image(1, 1, &[a]), image(1, 1, &[b])],
    );
    assert_eq!(c, [a, b, b, a, b, b, a, b, b]);
    assert_eq!(d, [3.; 9]);
}

#[test]
fn bilinear_uses_premultiplied_taps_and_composites_in_depth_order() {
    let hidden = [255, 255, 0, 0];
    let ramp = [hidden, RED];
    let blend = image(2, 1, &ramp);
    let far = image(1, 1, &[BLUE]);
    let (c, d) = draw(
        camera(),
        settings(1, 1),
        &[card(&[pose(-3., 0.)]), card(&[pose(-2., 0.)])],
        &[far, blend],
    );
    assert_eq!((c[0], d[0]), ([128, 0, 128, 255], 2.));
    let (c, d) = draw(
        camera(),
        settings(1, 1),
        &[card(&[pose(-1., 0.)]), card(&[pose(-2., 0.)])],
        &[image(1, 1, &[hidden]), blend],
    );
    assert_eq!((c[0], d[0]), ([255, 0, 0, 128], 2.));
}

#[test]
fn camera_roll_and_parent_translation_preserve_local_scale() {
    let mut cam = camera();
    cam.position_m = [2., 3., 4.];
    cam.rotation_deg[2] = 90.;
    let mut local = pose(0., 0.);
    local.scale = [0.25, 0.5, 1.];
    local.translation_m[1] = 1.;
    let mut parent = pose(1., 0.);
    parent.translation_m = [2., 3., 1.];
    let (c, d) = draw(
        cam,
        settings(3, 3),
        &[card(&[local, parent])],
        &[image(1, 1, &[RED])],
    );
    assert_eq!(
        c,
        [CLEAR, CLEAR, CLEAR, CLEAR, RED, RED, CLEAR, CLEAR, CLEAR]
    );
    assert_eq!(d, [0., 0., 0., 0., 3., 3., 0., 0., 0.]);
}

#[test]
fn invalid_inputs_fail_before_writing_either_plane() {
    let size = settings(1, 1);
    let valid = pose(-2., 0.);
    for scale in [0., -1., f32::NAN, f32::INFINITY, 1001.] {
        let mut bad = valid;
        bad.scale[2] = scale;
        assert!(prepare(camera(), size, &[card(&[bad])]).is_err());
    }
    let cards = [card(std::slice::from_ref(&valid))];
    for invalid in [settings(0, 1), settings(4097, 1), settings(1, u32::MAX)] {
        assert!(prepare(camera(), invalid, &cards).is_err());
    }
    let mut bad = camera();
    bad.far_m = bad.near_m;
    assert!(prepare(bad, size, &cards).is_err());
    bad = camera();
    bad.focal_mm = f32::NAN;
    assert!(prepare(bad, size, &cards).is_err());
    assert!(prepare(camera(), size, &[cards[0]; 5]).is_err());
    let scene = prepare(camera(), size, &cards).unwrap();
    let mut color = [BLUE];
    let mut depth = [-1.];
    for texture in [image(2, 1, &[RED]), image(u32::MAX, 1, &[])] {
        assert!(shade(&scene, &[texture], &mut color, &mut depth).is_err());
    }
    assert!(shade(&scene, &[], &mut color, &mut depth).is_err());
    assert!(shade(&scene, &[image(1, 1, &[RED])], &mut color, &mut []).is_err());
    assert_eq!((color, depth), ([BLUE], [-1.]));
}

#[test]
fn camera_yaw_and_xyz_object_rotation_are_inverted_in_reverse_order() {
    // Rx(90), Ry(90), Rz(90) together turn the front normal toward +X
    // and keep local +Y upright. Camera yaw +90 looks down world -X.
    let mut cam = camera();
    cam.position_m = [2., 0., 0.];
    cam.rotation_deg[1] = 90.;
    let mut object = pose(0., 90.);
    object.rotation_deg = [90.; 3];
    let (c, d) = draw(
        cam,
        settings(2, 1),
        &[Card {
            size_m: [2., 1.],
            transforms: &[object],
        }],
        &[image(2, 1, &[RED, BLUE])],
    );
    assert_eq!(c, [RED, BLUE]);
    assert_eq!(d, [2.; 2]);
}

#[test]
fn horizontal_boundary_belongs_to_lower_card_and_repeated_textures_are_legal() {
    let mut top = pose(-1., 0.);
    top.translation_m[1] = 2.;
    let mut bottom = top;
    bottom.translation_m[1] = -2.;
    let alpha = [[10, 20, 30, 128]];
    let half = image(1, 1, &alpha);
    let (c, d) = draw(
        camera(),
        settings(1, 1),
        &[
            card(&[top]),
            card(&[bottom]),
            card(&[bottom]),
            card(&[pose(-2., 0.)]),
        ],
        &[image(1, 1, &[BLUE]), half, half, image(1, 1, &[RED])],
    );
    assert_eq!(c, [[71, 15, 23, 255]]);
    assert_eq!(d, [1.]);
}

#[test]
fn fully_transparent_texels_contribute_neither_hidden_rgb_nor_depth() {
    let (c, d) = draw(
        camera(),
        settings(2, 1),
        &[card(&[pose(-1., 0.)])],
        &[image(1, 1, &[[1, 7, 8, 0]])],
    );
    assert_eq!(c, [CLEAR; 2]);
    assert_eq!(d, [0.; 2]);
}

#[test]
fn accumulated_transform_must_remain_representable() {
    let mut grow = pose(0., 0.);
    grow.scale = [1000.; 3];
    assert!(prepare(camera(), settings(1, 1), &[card(&[grow; 16])]).is_err());
    let mut shrink = grow;
    shrink.scale = [0.001; 3];
    assert!(prepare(camera(), settings(1, 1), &[card(&[shrink; 16])]).is_err());
}

#[test]
fn aligned_transparent_texels_do_not_pick_up_roundoff_coverage() {
    let mut plate = [RED; 17];
    for i in (0..17).step_by(2) {
        plate[i] = CLEAR;
    }
    let (c, d) = draw(
        camera(),
        settings(17, 1),
        &[Card {
            size_m: [17., 1.],
            transforms: &[pose(-17., 0.)],
        }],
        &[image(17, 1, &plate)],
    );
    assert_eq!(c, plate);
    for (i, z) in d.iter().enumerate() {
        assert_eq!(*z, if i % 2 == 0 { 0. } else { 17. }, "column {i}");
    }
}

#[test]
#[ignore = "opt-in CPU reference workload, compile with -O"]
fn full_and_proxy_workloads() {
    use std::{hint::black_box, time::Instant};

    for (w, h) in [(960, 540), (1920, 1080)] {
        let n = (w * h) as usize;
        let front = vec![[255, 0, 0, 128]; n];
        let back = vec![BLUE; n];
        let textures = [image(w, h, &front), image(w, h, &back)];
        let mut color = vec![CLEAR; n];
        let mut depth = vec![0.; n];
        let near = [pose(-2., 0.)];
        let far = [pose(-3., 0.)];
        let cards = [card(&near), card(&far)];
        let start = Instant::now();
        let scene = prepare(camera(), settings(w, h), black_box(&cards)).unwrap();
        let setup_ns = start.elapsed().as_nanos();
        let mut times = Vec::new();
        for _ in 0..21 {
            let start = Instant::now();
            shade(&scene, black_box(&textures), &mut color, &mut depth).unwrap();
            times.push(start.elapsed().as_nanos());
            assert!(color.iter().all(|&p| p == [128, 0, 127, 255]));
            assert!(depth.iter().all(|&d| d == 2.));
        }
        let first = times.remove(0);
        println!("{w}x{h} setup_ns={setup_ns} first_ns={first} warm_ns={times:?}");
        times.sort_unstable();
        println!(
            "p50_ns={} p95_ns={} buffer_bytes={}",
            times[9],
            times[18],
            n * 16
        );
    }
}

#[test]
fn positive_filtered_alpha_sets_depth_before_byte_rounding() {
    // One of four equally weighted taps has alpha 1/255.
    let plate = [[255, 0, 0, 1], CLEAR, CLEAR, CLEAR];
    let (c, d) = draw(
        camera(),
        settings(1, 1),
        &[card(&[pose(-2., 0.)])],
        &[image(2, 2, &plate)],
    );
    assert_eq!(c, [[255, 0, 0, 0]]);
    assert_eq!(d, [2.]);
}

#[test]
fn changing_horizontal_aperture_changes_both_axes_with_square_pixels() {
    let mut cam = camera();
    cam.aperture_mm = 72.;
    // Focal length is 3 pixels. At depth 3 the card spans 2x2 pixels,
    // with its horizontal boundaries exactly on two sample centers.
    let (c, d) = draw(
        cam,
        settings(6, 3),
        &[Card {
            size_m: [2., 2.],
            transforms: &[pose(-3., 0.)],
        }],
        &[image(1, 1, &[RED])],
    );
    for y in 0..3 {
        for x in 0..6 {
            let i = y * 6 + x;
            let expected = if y < 2 && (2..4).contains(&x) {
                (RED, 3.)
            } else {
                (CLEAR, 0.)
            };
            assert_eq!((c[i], d[i]), expected, "{x},{y}");
        }
    }
}
