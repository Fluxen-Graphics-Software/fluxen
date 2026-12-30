//! Independent pixel-edge-origin witnesses for the quadrilateral constructor.
use fluxen::algorithms::{MotionError, ProjectiveWarp, warp_rgba8_projective};

type Quad = [[f64; 2]; 4];
const SIZE: [u32; 2] = [17, 17];
const OUTPUT: Quad = [[0.5, 0.5], [16.5, 0.5], [16.5, 16.5], [0.5, 16.5]];

#[test]
fn quarter_turn_keeps_the_half_pixel_origin_and_sampling_direction() {
    let input = [[16.5, 0.5], [16.5, 16.5], [0.5, 16.5], [0.5, 0.5]];
    let warp = ProjectiveWarp::from_center_quads(OUTPUT, input, SIZE).unwrap();
    let inverse = ProjectiveWarp::from_center_quads(input, OUTPUT, SIZE).unwrap();
    // The rectangular grid has an integer-index rotation about (8, 8).
    assert_eq!(warp.matrix, [0., -1., 16., 1., 0., 0., 0., 0., 1.]);
    assert_eq!(warp.sample_center(SIZE, [2.5, 7.5]), Some([9.5, 2.5]));
    assert_eq!(inverse.sample_center(SIZE, [9.5, 2.5]), Some([2.5, 7.5]));
    assert_eq!(
        ProjectiveWarp::from_center_quads(OUTPUT, OUTPUT, SIZE).unwrap(),
        ProjectiveWarp::identity()
    );
}

#[test]
fn perspective_matches_independent_rational_maps_across_the_raster() {
    // In index coordinates, u = (x + 2)/(1 + x/32), v = (y + 3)/(1 + x/32).
    // These pins are in edge-origin coordinates. None of the interior samples votes.
    let input = [[2.5, 3.5], [12.5, 2.5], [12.5, 79. / 6.], [2.5, 19.5]];
    let forward = ProjectiveWarp::from_center_quads(OUTPUT, input, SIZE).unwrap();
    let reverse = ProjectiveWarp::from_center_quads(input, OUTPUT, SIZE).unwrap();
    for row in 0..17 {
        for column in 0..17 {
            let (x, y) = (f64::from(column), f64::from(row));
            let center = [x as f32 + 0.5, y as f32 + 0.5];
            let scale = 1. + x / 32.;
            let original_x = (x - 2.) / (1. - x / 32.);
            for (warp, expected) in [
                (forward, [(x + 2.) / scale + 0.5, (y + 3.) / scale + 0.5]),
                (
                    reverse,
                    [original_x + 0.5, y * (1. + original_x / 32.) - 2.5],
                ),
            ] {
                let actual = warp.sample_center(SIZE, center).unwrap();
                for axis in 0..2 {
                    assert!(
                        (f64::from(actual[axis]) - expected[axis]).abs() < 1e-5,
                        "{center:?} -> {actual:?}, expected {expected:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn fractional_exterior_taps_keep_hidden_rgb_and_independent_alpha() {
    let input = OUTPUT.map(|[x, y]| [x - 0.25, y]);
    let warp = ProjectiveWarp::from_center_quads(OUTPUT, input, SIZE).unwrap();
    assert_eq!(warp.sample_center(SIZE, [0.5, 0.5]), Some([0.25, 0.5]));
    let mut bytes = [0, 252, 0, 0].repeat(17 * 17);
    bytes[..4].copy_from_slice(&[252, 0, 0, 252]);
    let result = warp_rgba8_projective(&bytes, 17, 17, warp).unwrap();
    assert_eq!(&result[..4], &[189, 0, 0, 189]);
    assert_eq!(&result[4..8], &[63, 189, 0, 63]);
    assert_eq!(&result[8..12], &[0, 252, 0, 0]);
}

#[test]
fn invalid_quads_and_unsafe_rasters_still_fail() {
    let [a, b, c, d] = OUTPUT;
    for bad in [
        [a, b, a, d],
        [a, d, c, b],
        [a, b, [2.5, 1.5], d],
        [a, b, c, [f64::NAN, 1.]],
        [a, b, c, [f64::INFINITY, 1.]],
    ] {
        for (output, input) in [(bad, OUTPUT), (OUTPUT, bad)] {
            assert_eq!(
                ProjectiveWarp::from_center_quads(output, input, SIZE),
                Err(MotionError::InvalidTransform)
            );
        }
    }
    for size in [[0, 17], [17, 0], [u32::MAX, 17]] {
        assert_eq!(
            ProjectiveWarp::from_center_quads(OUTPUT, OUTPUT, size),
            Err(MotionError::InvalidTransform)
        );
    }
    // The pins stop at index 16. The map has a pole at index 20.
    let pole = [[0.5, 0.5], [80.5, 0.5], [80.5, 80.5], [0.5, 16.5]];
    ProjectiveWarp::from_center_quads(OUTPUT, pole, SIZE).unwrap();
    assert_eq!(
        ProjectiveWarp::from_center_quads(OUTPUT, pole, [21, 17]),
        Err(MotionError::InvalidTransform)
    );
}

#[test]
fn precision_limits_are_checked_after_conversion_to_index_coordinates() {
    let fit = |offset: f64| {
        let input = OUTPUT.map(|[x, y]| [x + 1_048_576. + offset, y]);
        ProjectiveWarp::from_center_quads(OUTPUT, input, SIZE)
    };
    // At 2^20, f32 spacing is 1/8. The exact 1/32-pixel error is admissible.
    assert_eq!(fit(1. / 32.).unwrap().matrix[2], 1_048_576.);
    assert_eq!(fit(3. / 64.), Err(MotionError::InvalidTransform));
}
