//! Public inverse sampling and signed displacement across the document boundary.
use fluxen::algorithms::{
    AffineWarp, AffineWarpError, ProjectiveWarp, warp_rgba8_affine, warp_rgba8_affine_to_extent,
};

#[test]
fn half_pixel_centers_are_checked_on_the_destination_only() {
    let identity = ProjectiveWarp::identity();
    for center in [[0.5, 0.5], [4.5, 2.5], [2.25, 1.75]] {
        assert_eq!(identity.sample_center([5, 3], center), Some(center));
    }
    for center in [
        [0.49, 0.5],
        [4.51, 1.5],
        [0.5, 0.49],
        [1.5, 2.51],
        [f32::NAN, 1.],
        [1., f32::INFINITY],
    ] {
        assert_eq!(identity.sample_center([5, 3], center), None);
    }
    assert_eq!(identity.sample_center([1, 1], [0.5; 2]), Some([0.5; 2]));
    assert_eq!(identity.sample_center([1, 1], [0.75, 0.5]), None);
    for size in [[0, 3], [1, 0], [u32::MAX, 2]] {
        assert_eq!(identity.sample_center(size, [0.5; 2]), None);
    }
    let shifted = ProjectiveWarp::new([1., 0., -3., 0., 1., 5., 0., 0., 1.]).unwrap();
    assert_eq!(shifted.sample_center([5, 3], [0.5, 2.5]), Some([-2.5, 7.5]));
}

#[test]
fn perspective_divides_before_restoring_the_half_pixel_offset() {
    let map = ProjectiveWarp::new([2., 0., 1., 0., 1., 1., 0.25, 0., 1.]).unwrap();
    assert_eq!(map.sample_center([5, 3], [0.5, 0.5]), Some([1.5, 1.5]));
    assert_eq!(map.sample_center([5, 3], [4.5, 1.5]), Some([5., 1.5]));
    let sample = map.sample_center([5, 3], [2.5, 1.75]).unwrap();
    assert!((sample[0] - 23. / 6.).abs() <= f32::EPSILON * 2.);
    assert_eq!(sample[1], 2.);
    let pole = ProjectiveWarp::new([1., 0., 0., 0., 1., 0., -0.5, 0., 1.]).unwrap();
    assert_eq!(pole.sample_center([5, 3], [0.5; 2]), None);
    assert_eq!(pole.sample_center([2, 3], [0.5; 2]), Some([0.5; 2]));
    for matrix in [
        [1., 0., f32::NAN, 0., 1., 0., 0., 0., 1.],
        [1., 0., 0., 0., 0., 0., 0., 0., 1.],
        [1., 0., 0., 0., 1., 0., 0., 0., 0.],
    ] {
        assert_eq!(
            ProjectiveWarp { matrix }.sample_center([5, 3], [0.5; 2]),
            None
        );
    }
}

#[test]
fn fractional_forward_shift_uses_inverse_taps_with_zero_extension() {
    let forward = AffineWarp::from_translation([0.5, 0.]).unwrap();
    assert_eq!(forward, AffineWarp::new([1., 0., -0.5], [0., 1., 0.]));
    let row = [40, 80, 0, 0, 120, 0, 40, 200];
    assert_eq!(
        warp_rgba8_affine(&row, 2, 1, forward).unwrap(),
        [20, 40, 0, 0, 80, 40, 20, 100]
    );
    for shift in [[f32::NAN, 0.], [1., f32::INFINITY]] {
        assert_eq!(
            AffineWarp::from_translation(shift),
            Err(AffineWarpError::InvalidTransform)
        );
    }
}

#[test]
fn crop_origin_is_a_source_offset_even_when_partly_outside() {
    let map = AffineWarp::crop([-1, 1]);
    assert_eq!(map, AffineWarp::new([1., 0., -1.], [0., 1., 1.]));
    let input = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 12, 13, 14, 15];
    let expected = [
        [0; 4],
        [8, 9, 10, 0],
        [12, 13, 14, 15],
        [0; 4],
        [0; 4],
        [0; 4],
        [0; 4],
        [0; 4],
    ];
    assert_eq!(
        warp_rgba8_affine_to_extent(&input, 2, 2, 4, 2, map).unwrap(),
        expected.concat()
    );
}

#[test]
fn accepted_centers_replay_in_both_directions_without_a_prediction() {
    use fluxen::algorithms::tracking::{Error, point_shift};

    let origin = [7.5, 6.5];
    let current = [10.5, 4.5];
    let mut image = vec![0_u8; 17 * 13 * 4];
    let index = 4 * (6 * 17 + 7);
    image[index..index + 4].copy_from_slice(&[255, 0, 0, 255]);
    let movement = point_shift(origin, current, false).unwrap();
    let inverse = point_shift(origin, current, true).unwrap();
    assert_eq!(movement, [3., -2.]);
    assert_eq!(inverse, [-3., 2.]);
    let forward = AffineWarp::from_translation(movement).unwrap();
    let back = AffineWarp::from_translation(inverse).unwrap();
    let moved = warp_rgba8_affine(&image, 17, 13, forward).unwrap();
    let mut expected = vec![0; image.len()];
    let target = 4 * (4 * 17 + 10);
    expected[target..target + 4].copy_from_slice(&[255, 0, 0, 255]);
    assert_eq!(moved, expected);
    assert_eq!(warp_rgba8_affine(&moved, 17, 13, back).unwrap(), image);
    assert_eq!(point_shift(origin, [16.75, 3.], false), Ok([9.25, -3.5]));
    assert_eq!(point_shift(origin, [16.75, 3.], true), Ok([-9.25, 3.5]));
    assert_eq!(
        point_shift(origin, [f32::NAN, 1.], true),
        Err(Error::InvalidCenter)
    );
    assert_eq!(
        point_shift([-f32::MAX, 0.], [f32::MAX, 0.], false),
        Err(Error::InvalidCenter)
    );
}
