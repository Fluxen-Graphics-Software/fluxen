//! Linear RGB display encoding on the public CPU path.

use fluxen::algorithms::{LinearDisplayError, linear_srgb_to_rgba8};

#[test]
fn clips_before_encoding_rgb_and_keeps_straight_alpha() {
    let input = [
        [-2.0, 2.0, 0.25, -0.5],
        [0.5, 0.125, 0.75, 1.5],
        [0.0031308, 0.004, 0.18, 0.5],
        [0.25, 0.5, 0.18, 0.0],
        [0.001, 0.01, 0.125, 0.25],
        [f32::MAX, -f32::MAX, 1.0, 0.75],
    ];
    let original = input;
    assert_eq!(
        linear_srgb_to_rgba8(&input).unwrap(),
        [
            0, 255, 137, 0, 188, 99, 225, 255, 10, 13, 118, 128, 137, 188, 118, 0, 3, 25, 99, 64,
            255, 0, 255, 191,
        ]
    );
    assert_eq!(input, original);
}

#[test]
fn alpha_half_steps_round_up_without_a_transfer_function() {
    let input = [
        [0.0, 0.0, 0.0, 0.5 / 255.0],
        [0.0, 0.0, 0.0, 127.5 / 255.0],
        [0.0, 0.0, 0.0, 254.5 / 255.0],
    ];
    assert_eq!(
        linear_srgb_to_rgba8(&input).unwrap(),
        [0, 0, 0, 1, 0, 0, 0, 128, 0, 0, 0, 255]
    );
    assert!(linear_srgb_to_rgba8(&[]).unwrap().is_empty());
}

#[test]
fn nonfinite_samples_fail_without_returning_a_partial_frame() {
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for channel in 0..4 {
            let mut input = [[0.0; 4], [1.0; 4]];
            input[1][channel] = value;
            assert_eq!(
                linear_srgb_to_rgba8(&input),
                Err(LinearDisplayError::NonFinitePixel { index: 1 })
            );
        }
    }
}
