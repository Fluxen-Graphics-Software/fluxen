use fluxen::algorithms::{
    AffineWarp, BilinearTranslationWarp, MotionError, ProjectiveWarp, warp_rgba8_affine,
    warp_rgba8_affine_to_extent, warp_rgba8_bilinear_translation, warp_rgba8_projective,
};

#[cfg(feature = "wgpu")]
mod support;

const PIXEL: [u8; 4] = [9, 37, 91, 255];
const CLEAR: [u8; 4] = [0, 0, 0, 0];
const EDGE_PIXEL: [u8; 4] = [240, 160, 80, 200];
const LIMIT: f32 = (1_u64 << 63) as f32;

fn projective_sample(x: f32, y: f32, w: f32) -> Vec<u8> {
    let warp = ProjectiveWarp::new([1.0, 0.0, x, 0.0, 1.0, y, 0.0, 0.0, w]).unwrap();
    warp_rgba8_projective(&EDGE_PIXEL, 1, 1, warp).unwrap()
}

fn affine_sample(x: f32, y: f32) -> Vec<u8> {
    let warp = AffineWarp::new([1.0, 0.0, x], [0.0, 1.0, y]);
    warp_rgba8_affine(&EDGE_PIXEL, 1, 1, warp).unwrap()
}

fn translation_sample(x: f32, y: f32) -> Vec<u8> {
    let warp = BilinearTranslationWarp::new(x, y);
    warp_rgba8_bilinear_translation(&EDGE_PIXEL, 1, 1, warp).unwrap()
}

#[test]
fn projective_x_at_two_to_the_63_is_clear() {
    assert_eq!(projective_sample(LIMIT, 0.0, 1.0), CLEAR);
}

#[test]
fn projective_y_at_two_to_the_63_is_clear() {
    assert_eq!(projective_sample(0.0, LIMIT, 1.0), CLEAR);
}

#[test]
fn affine_x_at_two_to_the_63_is_clear() {
    assert_eq!(affine_sample(LIMIT, 0.0), CLEAR);
}

#[test]
fn affine_y_at_two_to_the_63_is_clear() {
    assert_eq!(affine_sample(0.0, LIMIT), CLEAR);
}

#[test]
fn translation_x_at_two_to_the_63_is_clear() {
    assert_eq!(translation_sample(LIMIT, 0.0), CLEAR);
}

#[test]
fn translation_y_at_two_to_the_63_is_clear() {
    assert_eq!(translation_sample(0.0, LIMIT), CLEAR);
}

#[test]
fn projective_division_can_exceed_the_integer_range() {
    assert_eq!(projective_sample(f32::MAX, 0.0, 0.5), CLEAR);
    assert_eq!(projective_sample(-LIMIT * 0.5, 0.0, -0.5), CLEAR);
}

#[test]
fn host_bilinear_sampling_preserves_partial_edges_and_zero_extension() {
    let below_limit = f32::from_bits(LIMIT.to_bits() - 1);
    for (x, y, expected) in [
        (0.0, 0.0, EDGE_PIXEL),
        (-0.25, 0.0, [180, 120, 60, 150]),
        (0.25, 0.0, [180, 120, 60, 150]),
        (0.0, -0.75, [60, 40, 20, 50]),
        (0.0, 0.75, [60, 40, 20, 50]),
        (-0.5, 0.5, [60, 40, 20, 50]),
        (-1.0, 0.0, CLEAR),
        (1.0, 0.0, CLEAR),
        (0.0, -1.0, CLEAR),
        (0.0, 1.0, CLEAR),
        (-LIMIT, 0.0, CLEAR),
        (0.0, -LIMIT, CLEAR),
        (below_limit, 0.0, CLEAR),
        (0.0, below_limit, CLEAR),
    ] {
        assert_eq!(
            projective_sample(x, y, 1.0),
            expected,
            "projective ({x}, {y})"
        );
        assert_eq!(affine_sample(x, y), expected, "affine ({x}, {y})");
        assert_eq!(translation_sample(x, y), expected, "translation ({x}, {y})");
    }
}

#[test]
fn affine_sampling_uses_source_extent_for_partial_taps() {
    let input = [9, 37, 91, 255, 240, 160, 80, 200];
    let warp = AffineWarp::new([1.0, 0.0, 1.25], [0.0, 1.0, 0.0]);
    let output = warp_rgba8_affine_to_extent(&input, 2, 1, 1, 1, warp).unwrap();
    assert_eq!(output, [180, 120, 60, 150]);
}

#[test]
fn extreme_coordinate_clears_only_the_affected_pixel() {
    let input = [9, 37, 91, 255, 240, 160, 80, 200];
    let expected = [9, 37, 91, 255, 0, 0, 0, 0];
    let affine = AffineWarp::new([LIMIT, 0.0, 0.0], [0.0, 1.0, 0.0]);
    let projective = ProjectiveWarp::new([LIMIT, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]).unwrap();
    assert_eq!(warp_rgba8_affine(&input, 2, 1, affine).unwrap(), expected);
    assert_eq!(
        warp_rgba8_projective(&input, 2, 1, projective).unwrap(),
        expected
    );
}

fn origin_cases() -> [([f32; 9], [u8; 4]); 11] {
    let diagonal = |x, z| [x, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, z];
    let reported = 2.0_f32.powi(-21);
    let limit = f32::EPSILON;
    let below = f32::from_bits(limit.to_bits() - 1);
    let above = f32::from_bits(limit.to_bits() + 1);
    [
        (diagonal(1.0, reported), PIXEL),
        (diagonal(1.0, -reported), PIXEL),
        // Doubling the first coefficient keeps the determinant above the cutoff.
        (diagonal(2.0, below), CLEAR),
        (diagonal(2.0, -below), CLEAR),
        (diagonal(2.0, limit), CLEAR),
        (diagonal(2.0, -limit), CLEAR),
        (diagonal(2.0, above), PIXEL),
        (diagonal(2.0, -above), PIXEL),
        (ProjectiveWarp::identity().matrix, PIXEL),
        ([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0], CLEAR),
        ([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], CLEAR),
    ]
}

#[test]
fn host_projective_origin_obeys_signed_cutoff() {
    for (matrix, expected) in origin_cases() {
        let warp = ProjectiveWarp::new(matrix).unwrap();
        let pixels = warp_rgba8_projective(&PIXEL, 1, 1, warp).unwrap();
        assert_eq!(pixels, expected, "host origin for {matrix:?}");
    }
}

#[test]
fn invalid_projective_transforms_are_rejected_before_sampling() {
    for z in [0.0, f32::EPSILON, -f32::EPSILON, f32::NAN, f32::INFINITY] {
        let matrix = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, z];
        assert_eq!(
            ProjectiveWarp::new(matrix),
            Err(MotionError::InvalidTransform),
            "constructor for {matrix:?}"
        );
        assert_eq!(
            warp_rgba8_projective(&PIXEL, 1, 1, ProjectiveWarp { matrix }),
            Err(MotionError::InvalidTransform),
            "host for {matrix:?}"
        );
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn graph_session_projective_origin_obeys_signed_cutoff() {
    use fluxen::{
        graph::{GraphSession, ProjectiveWarpNode, RenderGraph},
        prelude::{
            AlphaMode, ColorMetadata, ColorSpace, FrameDesc, TextureDesc, TextureUsage, Timestamp,
        },
    };

    let image = TextureDesc::rgba8_2d(
        1,
        1,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
    );
    let frame = FrameDesc {
        image,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
        index: 0,
        timestamp: Timestamp(0.0),
    };
    for (matrix, expected) in origin_cases() {
        let warp = ProjectiveWarp::new(matrix).unwrap();
        let mut graph = RenderGraph::new();
        let source = graph.import_texture(image).unwrap();
        let output = graph.attach(ProjectiveWarpNode::new(source, warp)).unwrap();
        let Some(mut session) =
            support::session_or_skip(GraphSession::for_frames(graph, source, output, 1))
        else {
            return;
        };
        let result = session.process(frame, PIXEL.to_vec()).unwrap();
        println!(
            "{:?} {matrix:?} -> {:?}",
            session.adapter_identity(),
            result.pixels
        );
        assert_eq!(
            result.pixels, expected,
            "GraphSession origin for {matrix:?}"
        );
    }
}
