use motionforge::algorithms::{
    SimilarityRegistration, SimilarityRegistrationConfig, SimilarityRegistrationError,
    warp_rgba8_affine,
};

#[test]
fn similarity_registration_preserves_subpixel_accuracy_on_multifocus_control_proxy() {
    const WIDTH: u32 = 160;
    const HEIGHT: u32 = 120;
    const MAXIMUM_ITERATIONS: usize = 200;

    let reference = textured_fixture(WIDTH, HEIGHT);
    let moving_to_reference = similarity_about_center(WIDTH, HEIGHT, 0.025, 1.025, 0.65, -0.4);
    let moving = warp_rgba8_affine(&reference, WIDTH, HEIGHT, moving_to_reference)
        .expect("known transform should create a deterministic proxy pair");
    let config = SimilarityRegistrationConfig::new(0.08, 0.94, 1.08, 0.65)
        .expect("valid similarity-registration bounds")
        .with_maximum_iterations(MAXIMUM_ITERATIONS)
        .expect("positive iteration budget");

    let estimate = SimilarityRegistration::new(config)
        .estimate_rgba8(&reference, &moving, WIDTH, HEIGHT)
        .expect("textured 160x120 control proxies should register");

    assert_mapping_residual_below(
        estimate.reference_to_moving,
        inverse_similarity(moving_to_reference),
        WIDTH,
        HEIGHT,
        0.5,
    );
    assert!(
        estimate.confidence.is_finite() && estimate.confidence > 0.25,
        "proxy registration confidence should be finite and meaningful, got {}",
        estimate.confidence
    );
    assert!(
        estimate.overlap_ratio.is_finite() && (0.65..=1.0).contains(&estimate.overlap_ratio),
        "proxy registration overlap should respect its configured minimum, got {}",
        estimate.overlap_ratio
    );
    assert!(
        (1..=MAXIMUM_ITERATIONS).contains(&estimate.iterations_used),
        "proxy registration must report actual work within the requested budget, got {}",
        estimate.iterations_used
    );
}

#[test]
fn similarity_registration_returns_reference_to_moving_sampling_transform() {
    let (width, height) = (192_u32, 160_u32);
    let reference = textured_fixture(width, height);
    let moving_to_reference = similarity_about_center(width, height, 0.025, 1.025, 0.65, -0.4);
    let moving = warp_rgba8_affine(&reference, width, height, moving_to_reference)
        .expect("fixture transform should produce a valid moving image");

    let config = SimilarityRegistrationConfig::new(0.08, 0.94, 1.08, 0.65)
        .expect("valid similarity-registration bounds")
        .with_maximum_iterations(200)
        .expect("positive iteration budget");
    let estimate = SimilarityRegistration::new(config)
        .estimate_rgba8(&reference, &moving, width, height)
        .expect("textured images with sufficient overlap should register");

    let expected_reference_to_moving = inverse_similarity(moving_to_reference);
    assert!(
        (1..=200).contains(&estimate.iterations_used),
        "reported work must be an actual positive count within the requested budget, got {}",
        estimate.iterations_used
    );
    assert_mapping_residual_below(
        estimate.reference_to_moving,
        expected_reference_to_moving,
        width,
        height,
        0.5,
    );
    assert!(
        estimate.confidence.is_finite() && estimate.confidence > 0.25,
        "registration confidence should be finite and meaningful, got {}",
        estimate.confidence
    );
    assert!(
        (0.65..=1.0).contains(&estimate.overlap_ratio),
        "reported overlap should respect the configured minimum, got {}",
        estimate.overlap_ratio
    );

    let default_estimate = SimilarityRegistration::new(
        SimilarityRegistrationConfig::new(0.08, 0.94, 1.08, 0.65)
            .expect("valid default similarity-registration bounds"),
    )
    .estimate_rgba8(&reference, &moving, width, height)
    .expect("default search should register the same textured pair");
    assert_eq!(
        default_estimate.reference_to_moving, estimate.reference_to_moving,
        "the default budget must preserve the legacy full refinement result"
    );
    assert!(
        default_estimate.iterations_used <= 22 * 17,
        "default refinement work exceeded the legacy maximum seed-round count: {}",
        default_estimate.iterations_used
    );
}

#[test]
fn similarity_registration_rejects_low_texture_instead_of_returning_identity() {
    let (width, height) = (64_u32, 48_u32);
    let flat = [72_u8, 72, 72, 255].repeat((width * height) as usize);
    let config = SimilarityRegistrationConfig::new(0.12, 0.9, 1.1, 0.5)
        .expect("valid similarity-registration bounds");

    let result = SimilarityRegistration::new(config).estimate_rgba8(&flat, &flat, width, height);

    assert!(
        result.is_err(),
        "a flat frame has no reliable transform and must not silently return identity"
    );
}

#[test]
fn similarity_registration_rejects_periodic_pattern_with_ambiguous_matches() {
    let (width, height) = (128_u32, 96_u32);
    let periodic = periodic_fixture(width, height, 16);
    let config = SimilarityRegistrationConfig::new(0.08, 0.94, 1.08, 0.65)
        .expect("valid similarity-registration bounds")
        .with_maximum_iterations(200)
        .expect("positive iteration budget");

    let result =
        SimilarityRegistration::new(config).estimate_rgba8(&periodic, &periodic, width, height);

    assert!(
        matches!(
            result,
            Err(SimilarityRegistrationError::AmbiguousMatch { .. })
        ),
        "a repeated texture with equally plausible period shifts must return a typed ambiguity error, got {result:?}"
    );
}

#[test]
fn similarity_registration_config_rejects_invalid_search_bounds() {
    assert!(SimilarityRegistrationConfig::new(-0.1, 0.9, 1.1, 0.5).is_err());
    assert!(SimilarityRegistrationConfig::new(0.1, 0.0, 1.1, 0.5).is_err());
    assert!(SimilarityRegistrationConfig::new(0.1, 1.1, 1.0, 0.5).is_err());
    assert!(SimilarityRegistrationConfig::new(0.1, 0.9, 1.1, 0.0).is_err());
    assert!(SimilarityRegistrationConfig::new(0.1, 0.9, 1.1, 1.01).is_err());
}

#[test]
fn similarity_registration_config_rejects_zero_iteration_budget() {
    let config = SimilarityRegistrationConfig::new(0.08, 0.94, 1.08, 0.65)
        .expect("valid similarity-registration bounds");
    assert!(config.with_maximum_iterations(0).is_err());
}

fn textured_fixture(width: u32, height: u32) -> Vec<u8> {
    let mut pixels = vec![0_u8; (width * height * 4) as usize];
    let mut state = 0x9e37_79b9_u32;
    for y in 0..height {
        for x in 0..width {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let broad = ((x * 37 + y * 71 + (x * y) % 127) % 83) as u8;
            let value = 48_u8
                .saturating_add(broad)
                .saturating_add((state >> 27) as u8);
            let offset = ((y * width + x) * 4) as usize;
            pixels[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
        }
    }
    pixels
}

fn periodic_fixture(width: u32, height: u32, period: u32) -> Vec<u8> {
    let mut pixels = vec![0_u8; (width * height * 4) as usize];
    for y in 0..height {
        for x in 0..width {
            let tile_x = x % period;
            let tile_y = y % period;
            let value = (24 + (tile_x * 37 + tile_y * 71 + tile_x * tile_y * 13) % 208) as u8;
            let offset = ((y * width + x) * 4) as usize;
            pixels[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
        }
    }
    pixels
}

fn similarity_about_center(
    width: u32,
    height: u32,
    angle: f32,
    scale: f32,
    shift_x: f32,
    shift_y: f32,
) -> motionforge::algorithms::AffineWarp {
    let (sine, cosine) = angle.sin_cos();
    let a = scale * cosine;
    let b = scale * sine;
    let center_x = (width as f32 - 1.0) * 0.5;
    let center_y = (height as f32 - 1.0) * 0.5;
    motionforge::algorithms::AffineWarp::new(
        [a, -b, center_x - a * center_x + b * center_y + shift_x],
        [b, a, center_y - b * center_x - a * center_y + shift_y],
    )
}

fn inverse_similarity(
    transform: motionforge::algorithms::AffineWarp,
) -> motionforge::algorithms::AffineWarp {
    let determinant = transform.x[0] * transform.y[1] - transform.x[1] * transform.y[0];
    let a = transform.y[1] / determinant;
    let b = -transform.x[1] / determinant;
    let c = -transform.y[0] / determinant;
    let d = transform.x[0] / determinant;
    motionforge::algorithms::AffineWarp::new(
        [a, b, -(a * transform.x[2] + b * transform.y[2])],
        [c, d, -(c * transform.x[2] + d * transform.y[2])],
    )
}

fn assert_mapping_residual_below(
    actual: motionforge::algorithms::AffineWarp,
    expected: motionforge::algorithms::AffineWarp,
    width: u32,
    height: u32,
    max_residual: f32,
) {
    let center_x = (width as f32 - 1.0) * 0.5;
    let center_y = (height as f32 - 1.0) * 0.5;
    let points = [
        (0.0, 0.0),
        (width as f32 - 1.0, 0.0),
        (0.0, height as f32 - 1.0),
        (width as f32 - 1.0, height as f32 - 1.0),
        (center_x, center_y),
    ];
    for point in points {
        let actual_point = map_point(actual, point.0, point.1);
        let expected_point = map_point(expected, point.0, point.1);
        let residual = (actual_point.0 - expected_point.0).hypot(actual_point.1 - expected_point.1);
        assert!(
            residual <= max_residual,
            "mapped point {:?} differs by {residual:.3}px (maximum {max_residual:.3}px): actual {:?}, expected {:?}",
            point,
            actual_point,
            expected_point
        );
    }
}

fn map_point(transform: motionforge::algorithms::AffineWarp, x: f32, y: f32) -> (f32, f32) {
    (
        transform.x[0] * x + transform.x[1] * y + transform.x[2],
        transform.y[0] * x + transform.y[1] * y + transform.y[2],
    )
}
