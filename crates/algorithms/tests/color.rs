use motionforge_algorithms::{
    BrightnessContrast, ColorGrade, ColorProfile, ColorRange, ColorTransform, Curves, Exposure,
    Gamma, HueRotate, Levels, LiftGammaGain, Lut3d, Saturation, Sharpen, TransferFunction,
    Vibrance, WhiteBalance, brightness_contrast_rgba8, color_grade_rgba8,
    color_grade_with_lut_rgba8, exposure_rgba8, gamma_rgba8, hue_rotate_rgba8, levels_rgba8,
    lift_gamma_gain_rgba8, saturation_rgba8, vibrance_rgba8, white_balance_rgba8,
};

#[test]
fn color_references_preserve_alpha_and_shape() {
    let input = [20_u8, 80, 160, 17, 200, 100, 40, 231];

    let levels = levels_rgba8(&input, 2, 1, Levels::default()).unwrap();
    let exposure = exposure_rgba8(&input, 2, 1, Exposure::new(1.0).unwrap()).unwrap();
    let contrast =
        brightness_contrast_rgba8(&input, 2, 1, BrightnessContrast::new(0.1, 1.2).unwrap())
            .unwrap();
    let gamma = gamma_rgba8(&input, 2, 1, Gamma::new(1.2).unwrap()).unwrap();
    let white_balance =
        white_balance_rgba8(&input, 2, 1, WhiteBalance::new(7500.0, 0.1).unwrap()).unwrap();
    let lift_gamma_gain = lift_gamma_gain_rgba8(
        &input,
        2,
        1,
        LiftGammaGain::new([0.01; 3], [1.1; 3], [1.0; 3]).unwrap(),
    )
    .unwrap();
    let saturation = saturation_rgba8(&input, 2, 1, Saturation::new(1.2).unwrap()).unwrap();
    let vibrance = vibrance_rgba8(&input, 2, 1, Vibrance::new(0.3).unwrap()).unwrap();
    let hue = hue_rotate_rgba8(&input, 2, 1, HueRotate::new(20.0).unwrap()).unwrap();

    for output in [
        &levels,
        &exposure,
        &contrast,
        &gamma,
        &white_balance,
        &lift_gamma_gain,
        &saturation,
        &vibrance,
        &hue,
    ] {
        assert_eq!(output.len(), input.len());
        assert_eq!(output[3], input[3]);
        assert_eq!(output[7], input[7]);
    }
}

#[test]
fn levels_default_is_identity() {
    let input = [20_u8, 80, 160, 255, 200, 100, 40, 128];
    assert_eq!(
        levels_rgba8(&input, 2, 1, Levels::default()).unwrap(),
        input
    );
}

#[test]
fn color_settings_reject_invalid_values() {
    assert!(Exposure::new(f32::NAN).is_err());
    assert!(BrightnessContrast::new(1.1, 1.0).is_err());
    assert!(Levels::new(0.5, 0.5, 1.0, 0.0, 1.0).is_err());
    assert!(Gamma::new(0.0).is_err());
    assert!(WhiteBalance::new(1000.0, 2.0).is_err());
    assert!(LiftGammaGain::new([0.0; 3], [0.0; 3], [1.0; 3]).is_err());
    assert!(Saturation::new(-0.1).is_err());
    assert!(Vibrance::new(1.1).is_err());
    assert!(HueRotate::new(f32::NAN).is_err());
}

#[test]
fn identity_color_controls_preserve_pixels() {
    let input = [20_u8, 80, 160, 17, 200, 100, 40, 231];
    assert_eq!(gamma_rgba8(&input, 2, 1, Gamma::default()).unwrap(), input);
    assert_eq!(
        white_balance_rgba8(&input, 2, 1, WhiteBalance::default()).unwrap(),
        input
    );
    assert_eq!(
        lift_gamma_gain_rgba8(&input, 2, 1, LiftGammaGain::default()).unwrap(),
        input
    );
    assert_eq!(
        saturation_rgba8(&input, 2, 1, Saturation::default()).unwrap(),
        input
    );
    assert_eq!(
        vibrance_rgba8(&input, 2, 1, Vibrance::default()).unwrap(),
        input
    );
    assert_eq!(
        hue_rotate_rgba8(&input, 2, 1, HueRotate::default()).unwrap(),
        input
    );
}

#[test]
fn color_grade_identity_preserves_pixels_and_builder_overrides_controls() {
    let input = [20_u8, 80, 160, 17, 200, 100, 40, 231];
    assert_eq!(
        color_grade_rgba8(&input, 2, 1, ColorGrade::default()).unwrap(),
        input
    );

    let grade = ColorGrade::builder()
        .gamma(Gamma::new(1.2).unwrap())
        .saturation(Saturation::new(1.3).unwrap())
        .build();
    assert_eq!(grade.gamma.gamma, 1.2);
    assert_eq!(grade.saturation.amount, 1.3);
    assert_ne!(color_grade_rgba8(&input, 2, 1, grade).unwrap(), input);
}

#[test]
fn color_grade_can_apply_a_lut_after_its_primary_corrections() {
    let input = [20_u8, 80, 160, 17, 200, 100, 40, 231];
    let lut = Lut3d::identity(2).unwrap();
    assert_eq!(
        color_grade_with_lut_rgba8(&input, 2, 1, ColorGrade::default(), &lut).unwrap(),
        input
    );
}

#[test]
fn lut3d_parses_cube_data_and_identity_preserves_pixels() {
    let cube = "TITLE \"identity\"\nLUT_3D_SIZE 2\n0 0 0\n0 0 1\n0 1 0\n0 1 1\n1 0 0\n1 0 1\n1 1 0\n1 1 1\n";
    let lut = Lut3d::from_cube_str(cube).unwrap();
    assert_eq!(lut.size(), 2);
    assert_eq!(
        lut.apply_rgba8(&[0, 0, 0, 255, 255, 128, 64, 17], 2, 1)
            .unwrap(),
        vec![0, 0, 0, 255, 255, 128, 64, 17]
    );
    assert!(Lut3d::from_cube_str("LUT_3D_SIZE 3\n0 0 0\n").is_err());
}

#[test]
fn transfer_functions_make_lut_color_space_policy_explicit() {
    let encoded = 128.0 / 255.0;
    let linear = TransferFunction::Srgb.decode(encoded);
    assert!((linear - 0.21586).abs() < 0.001);
    assert!((TransferFunction::Srgb.encode(linear) - encoded).abs() < 0.001);

    let lut = Lut3d::identity(2).unwrap();
    let input = [128_u8, 64, 32, 255];
    assert_eq!(
        lut.apply_rgba8_with_transfer(
            &input,
            1,
            1,
            TransferFunction::Srgb,
            TransferFunction::Srgb,
        )
        .unwrap(),
        input
    );
}

#[test]
fn cube_domain_is_preserved_and_rejects_invalid_ranges() {
    let cube = "DOMAIN_MIN -0.5 -0.5 -0.5\nDOMAIN_MAX 1.5 1.5 1.5\nLUT_3D_SIZE 2\n0 0 0\n0 0 1\n0 1 0\n0 1 1\n1 0 0\n1 0 1\n1 1 0\n1 1 1\n";
    let lut = Lut3d::from_cube_str(cube).unwrap();
    assert_eq!(
        lut.apply_rgba8(&[0, 0, 0, 255], 1, 1).unwrap(),
        vec![64, 64, 64, 255]
    );
    assert!(Lut3d::from_cube_str("DOMAIN_MIN 1 0 0\nDOMAIN_MAX 1 1 1\nLUT_3D_SIZE 2\n").is_err());
}

#[test]
fn hdr_transfer_functions_round_trip_reference_values() {
    for value in [0.0, 0.001, 0.018, 0.18, 0.5, 1.0] {
        let pq = TransferFunction::Pq.encode(value);
        assert!((TransferFunction::Pq.decode(pq) - value).abs() < 0.00001);
        let hlg = TransferFunction::Hlg.encode(value);
        assert!((TransferFunction::Hlg.decode(hlg) - value).abs() < 0.00001);
    }
    assert!((TransferFunction::Pq.encode(0.18) - 0.8159).abs() < 0.002);
    assert!((TransferFunction::Hlg.encode(0.18) - 0.6724).abs() < 0.002);
}

#[test]
fn color_profiles_convert_primaries_and_preserve_alpha() {
    let transform = ColorTransform::new(ColorProfile::rec709(), ColorProfile::rec2020());
    let output = transform.apply_rgba8(&[255, 0, 0, 37], 1, 1).unwrap();
    assert_eq!(output[3], 37);
    assert!(output[0] > output[1]);
    assert!(output[0] > output[2]);
    assert_ne!(&output[..3], &[255, 0, 0]);
}

#[test]
fn color_profiles_make_video_range_conversion_explicit() {
    let full = ColorProfile::rec709();
    let limited = ColorProfile::rec709().with_range(ColorRange::Limited);
    let to_full = ColorTransform::new(limited, full);
    let output = to_full.apply_rgba8(&[16, 16, 16, 255], 1, 1).unwrap();
    assert!(output[0] < 2 && output[1] < 2 && output[2] < 2);

    let to_limited = ColorTransform::new(full, limited);
    let output = to_limited.apply_rgba8(&[0, 0, 0, 255], 1, 1).unwrap();
    assert_eq!(&output[..3], &[16, 16, 16]);
}

#[test]
fn curves_use_channel_specific_monotonic_interpolation() {
    let curves = Curves::new(
        [0.0, 0.2, 0.55, 0.85, 1.0],
        [0.0, 0.1, 0.35, 0.75, 1.0],
        [0.0, 0.3, 0.65, 0.9, 1.0],
    )
    .unwrap();
    let output = curves.apply_rgba8(&[128, 128, 128, 73], 1, 1).unwrap();
    assert!(output[0] > output[1]);
    assert!(output[2] > output[0]);
    assert_eq!(output[3], 73);
    assert!(Curves::new([0.0, 0.5, 0.4, 0.8, 1.0], [0.0; 5], [0.0; 5]).is_err());
}

#[test]
fn sharpen_preserves_alpha_and_changes_an_edge() {
    let input = [0, 0, 0, 255, 64, 64, 64, 255, 0, 0, 0, 17];
    let output = Sharpen::new(1.0)
        .unwrap()
        .apply_rgba8(&input, 3, 1)
        .unwrap();
    assert_eq!(output[11], 17);
    assert_ne!(output, input);
}

#[test]
fn curves_process_float_rgba_without_quantizing_hdr_storage() {
    let input = [0.0_f32, 0.25, 0.5, 1.0, 0.5, 2.0, 0.5, 1.0];
    let bytes = input
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect::<Vec<_>>();
    let output = Curves::new(
        [0.0, 0.05, 0.5, 0.95, 1.0],
        [0.0, 0.2, 0.5, 0.8, 1.0],
        [0.0, 0.1, 0.5, 0.9, 1.0],
    )
    .unwrap()
    .apply_rgba32_float_bytes(&bytes, 2, 1)
    .unwrap();
    let (sample_bytes, _) = output.as_chunks::<4>();
    let samples = sample_bytes
        .iter()
        .map(|chunk| f32::from_ne_bytes(*chunk))
        .collect::<Vec<_>>();
    assert!(samples[0] < input[0] + f32::EPSILON);
    assert!(samples[1] < input[1]);
    assert!(samples[5] > 1.0);
    assert_eq!(samples[3], 1.0);
}
