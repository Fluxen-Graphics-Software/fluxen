use fluxen::algorithms::{MotionError, ProjectiveWarp};

#[cfg(feature = "wgpu")]
mod support;

type Quad = [[f64; 2]; 4];
const PLATE: Quad = [[24., 24.], [72., 24.], [72., 56.], [24., 56.]];
const PINNED: Quad = [
    [26., 40. - 340. / 19.],
    [74., 40. - 340. / 21.],
    [74., 40. + 300. / 21.],
    [26., 40. + 300. / 19.],
];
const SIZE: [u32; 2] = [97, 81];

fn sample(warp: ProjectiveWarp, x: f32, y: f32) -> [f32; 2] {
    let [a, b, c, d, e, f, g, h, i] = warp.matrix;
    let z = g * x + h * y + i;
    [(a * x + b * y + c) / z, (d * x + e * y + f) / z]
}

#[test]
fn affine_and_identity_preserve_pixel_center_convention() {
    let fit = |input| ProjectiveWarp::from_quads(PLATE, input, SIZE).unwrap();
    assert_eq!(fit(PLATE), ProjectiveWarp::identity());
    let affine = fit(PLATE.map(|[x, y]| [2. * x + y - 4., y + 0.25]));
    assert_eq!(sample(affine, 2., 3.), [3., 3.25]);
}

#[test]
fn perspective_agrees_with_integer_reference_in_both_directions() {
    for (output, input, reference, center, expected) in [
        (
            PINNED,
            PLATE,
            [[2160, 0, 4320], [-205, 2394, 12890], [-5, 0, 2650]],
            [51.2, 39.],
            [48., 40.],
        ),
        (
            PLATE,
            PINNED,
            [[530, 0, -864], [40, 480, -2400], [1, 0, 432]],
            [48., 40.],
            [51.2, 39.],
        ),
    ] {
        let warp = ProjectiveWarp::from_quads(output, input, SIZE).unwrap();
        let check = |[x, y]: [f32; 2], target: [f64; 2]| {
            let actual = sample(warp, x, y);
            for (value, want) in actual.into_iter().zip(target) {
                assert!(
                    (f64::from(value) - want).abs() <= 1e-4,
                    "({x}, {y}) -> {actual:?}, expected {target:?}"
                );
            }
        };
        check(center, expected);
        for y in 0..81 {
            for x in 0..97 {
                let [u, v, w] = reference.map(|[a, b, c]: [i32; 3]| f64::from(a * x + b * y + c));
                check([x as f32, y as f32], [u / w, v / w]);
            }
        }
    }
}

#[test]
fn invalid_pairings_and_unrepresentable_geometry_are_rejected() {
    let [a, b, c, d] = PLATE;
    for bad in [
        [a, a, c, d],
        [a, b, [72., 40.], c],
        [a, c, b, d],
        [a, b, [35., 30.], d],
        [a, d, c, b],
        [a, b, c, [f64::NAN, 0.]],
        [a, b, c, [0., f64::INFINITY]],
        [a, b, [72., 24. + 1e-9], d],
        PLATE.map(|[x, y]| [x + 1e12, y]),
    ] {
        for (output, input) in [(bad, PLATE), (PLATE, bad)] {
            assert_eq!(
                ProjectiveWarp::from_quads(output, input, SIZE),
                Err(MotionError::InvalidTransform),
                "{output:?} -> {input:?}"
            );
        }
    }
    for size in [[0, 81], [97, 0], [u32::MAX, 81]] {
        assert_eq!(
            ProjectiveWarp::from_quads(PLATE, PLATE, size),
            Err(MotionError::InvalidTransform)
        );
    }
}

#[test]
fn pin_error_limit_is_inclusive_after_f32_rounding() {
    // At 2^20 the f32 spacing is 1/8 pixel. Both shifts round to the same integer.
    let fit = |fraction| {
        let input = PLATE.map(|[x, y]| [x + 1_048_576.0 + fraction, y]);
        ProjectiveWarp::from_quads(PLATE, input, SIZE)
    };
    assert_eq!(fit(1. / 32.).unwrap().matrix[2], 1_048_576.);
    assert_eq!(fit(3. / 64.), Err(MotionError::InvalidTransform));
}

#[test]
fn pole_is_checked_across_the_entire_output_after_rounding() {
    for pole in [90., 96., 96.000001] {
        let input =
            PLATE.map(|[x, y]| [10. + 4. * x / (pole - x), 40. + 4. * (y - 40.) / (pole - x)]);
        assert_eq!(
            ProjectiveWarp::from_quads(PLATE, input, SIZE),
            Err(MotionError::InvalidTransform),
            "pole at {pole}"
        );
        ProjectiveWarp::from_quads(PLATE, input, [81, 81]).unwrap();
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn projective_fit_preserves_impulse_and_transparent_border() {
    use fluxen::{
        algorithms::warp_rgba8_projective,
        graph::{GraphSession, ProjectiveWarpNode, RenderGraph},
        prelude::{
            AlphaMode, ColorMetadata, ColorSpace, FrameDesc, TextureDesc, TextureUsage, Timestamp,
        },
    };
    for (output, input, [sx, sy], row, left, pair, edge, alpha) in [
        (PINNED, PLATE, [48, 40], 39, 51, [160, 39], 95, 171),
        (PLATE, PINNED, [51, 39], 40, 47, [40, 160], 1, 58),
    ] {
        let warp = ProjectiveWarp::from_quads(output, input, SIZE).unwrap();
        let mut bytes = [0, 0, 0, 255].repeat(97 * 81);
        bytes[4 * (sy * 97 + sx)] = 200;
        let host = warp_rgba8_projective(&bytes, 97, 81, warp).unwrap();
        let image = TextureDesc::rgba8_2d(
            97,
            81,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
        );
        let mut graph = RenderGraph::new();
        let source = graph.import_texture(image).unwrap();
        let node = graph.attach(ProjectiveWarpNode::new(source, warp)).unwrap();
        let Some(mut session) =
            support::session_or_skip(GraphSession::for_frames(graph, source, node, 1))
        else {
            return;
        };
        let frame = FrameDesc {
            image,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Straight,
            },
            index: 0,
            timestamp: Timestamp(0.),
        };
        let gpu = session.process(frame, bytes).unwrap();
        println!("{:?}", session.adapter_identity());
        for (backend, pixels) in [("host", host), ("GPU", gpu.pixels)] {
            let mut red = vec![0; 97 * 81];
            red[row * 97 + left..row * 97 + left + 2].copy_from_slice(&pair);
            assert_eq!(pixels.len(), red.len() * 4);
            for (i, (pixel, want)) in pixels.as_chunks::<4>().0.iter().zip(red).enumerate() {
                assert_eq!(
                    &pixel[..3],
                    &[want, 0, 0],
                    "{backend} at ({},{})",
                    i % 97,
                    i / 97
                );
            }
            assert_eq!(
                pixels[4 * (40 * 97 + edge) + 3],
                alpha,
                "{backend} at edge {edge}"
            );
        }
    }
}
