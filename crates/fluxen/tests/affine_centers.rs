//! Public affine center conventions and independently specified pixels.
use fluxen::algorithms::{
    AffineWarp, AffineWarpError, warp_rgba8_affine, warp_rgba8_affine_to_extent,
};
use fluxen::graph::{Pass, RenderGraph};
use fluxen::prelude::{Extent, TextureDesc, TextureUsage};

#[test]
fn quarter_turns_are_exact_on_even_rectangles_and_wrap_in_both_directions() {
    let cases = [
        (0., [1., 0., 0.], [0., 1., 0.]),
        (90., [0., 1., 1.], [-1., 0., 2.]),
        (180., [-1., 0., 3.], [0., -1., 1.]),
        (270., [0., -1., 2.], [1., 0., -1.]),
    ];
    for (angle, x, y) in cases {
        for degrees in [angle, angle - 360., angle + 360.] {
            let map = AffineWarp::from_centered_transform([4, 2], [0.; 2], 1., degrees).unwrap();
            assert_eq!(map, AffineWarp::new(x, y), "{degrees} degrees");
        }
    }
}

#[test]
fn clockwise_output_and_inverse_translation_sample_the_intended_pixels() {
    let pixels = [1, 2, 3, 4, 5, 6, 7, 8, 9].map(|v| [v, 0, 0, 255]);
    let map = AffineWarp::from_centered_transform([3, 3], [0.; 2], 1., 90.).unwrap();
    let result = warp_rgba8_affine(pixels.as_flattened(), 3, 3, map).unwrap();
    assert_eq!(
        result,
        [7, 4, 1, 8, 5, 2, 9, 6, 3].map(|v| [v, 0, 0, 255]).concat()
    );
    let moved = AffineWarp::from_centered_transform([5, 3], [1., -1.], 2., 90.).unwrap();
    assert_eq!(moved, AffineWarp::new([0., 0.5, 2.], [-0.5, 0., 2.5]));
    let fractional = AffineWarp::from_centered_transform([5, 3], [0.5, -0.25], 2., 0.).unwrap();
    assert_eq!(
        fractional,
        AffineWarp::new([0.5, 0., 0.75], [0., 0.5, 0.625])
    );
    let diagonal = AffineWarp::from_centered_transform([3, 3], [0.; 2], 1., 45.).unwrap();
    assert_eq!(diagonal.x[0], std::f32::consts::FRAC_1_SQRT_2);
    assert_eq!(diagonal.y[0], -std::f32::consts::FRAC_1_SQRT_2);
    assert!((diagonal.x.iter().sum::<f32>() - 1.).abs() <= f32::EPSILON);
    assert_eq!(diagonal.y.iter().sum::<f32>(), 1.);
}

#[test]
fn reformat_aligns_endpoints_and_handles_singleton_axes_independently() {
    let input = [0, 40, 80, 120].map(|v| [v; 4]);
    let map = AffineWarp::reformat([2, 2], [3, 3]).unwrap();
    let result = warp_rgba8_affine_to_extent(input.as_flattened(), 2, 2, 3, 3, map).unwrap();
    assert_eq!(
        result,
        [0, 20, 40, 40, 60, 80, 80, 100, 120]
            .map(|v| [v; 4])
            .concat()
    );
    let center = AffineWarp::reformat([2, 2], [1, 1]).unwrap();
    assert_eq!(
        warp_rgba8_affine_to_extent(input.as_flattened(), 2, 2, 1, 1, center).unwrap(),
        [60; 4]
    );
    let strip = AffineWarp::reformat([4, 1], [1, 17]).unwrap();
    assert_eq!(strip, AffineWarp::new([0., 0., 1.5], [0.; 3]));
    let row = [12, 24, 48, 96].map(|v| [v; 4]);
    let out = warp_rgba8_affine_to_extent(row.as_flattened(), 4, 1, 1, 17, strip).unwrap();
    assert_eq!(out, vec![36; 68]);
}

#[test]
fn invalid_inputs_fail_before_coefficient_construction() {
    for zero in [[0, 1], [1, 0]] {
        assert_eq!(
            AffineWarp::reformat(zero, [1, 1]),
            Err(AffineWarpError::InvalidExtent)
        );
        assert_eq!(
            AffineWarp::reformat([1, 1], zero),
            Err(AffineWarpError::InvalidExtent)
        );
        assert_eq!(
            AffineWarp::from_centered_transform(zero, [0.; 2], 1., 0.),
            Err(AffineWarpError::InvalidExtent)
        );
    }
    for (translation, scale, degrees) in [
        ([0.; 2], 0., 0.),
        ([0.; 2], -1., 0.),
        ([0.; 2], f32::NAN, 0.),
        ([0.; 2], 1., f32::INFINITY),
        ([f32::NAN, 0.], 1., 0.),
        ([0., f32::NEG_INFINITY], 1., 0.),
        ([0.; 2], f32::from_bits(1), 0.),
    ] {
        assert_eq!(
            AffineWarp::from_centered_transform([3, 2], translation, scale, degrees),
            Err(AffineWarpError::InvalidTransform)
        );
    }
}

#[test]
fn reformat_uses_the_existing_affine_graph_with_separate_source_and_output_grids() {
    let mut graph = RenderGraph::new();
    let source = graph
        .import_texture(TextureDesc::rgba8_2d(9, 4, TextureUsage::SAMPLED))
        .unwrap();
    let map = AffineWarp::reformat([9, 4], [17, 1]).unwrap();
    let output = map
        .add_to_graph_with_extent(&mut graph, source, Extent::new_2d(17, 1))
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures()[1].desc.extent, Extent::new_2d(17, 1));
    let [Pass::Compute(pass)] = plan.passes() else {
        panic!("expected one affine pass")
    };
    assert_eq!(pass.shader.as_str(), "motionforge.warp.affine");
    assert_eq!(pass.reads, [source]);
    assert_eq!(pass.writes, [output]);
    assert_eq!(pass.workgroups, [2, 1, 1]);
    let mut expected = [9_u32, 4, 17, 1].map(u32::to_ne_bytes).concat();
    expected.extend(
        [0.5_f32, 0., 0., 0., 0., 1.5]
            .map(f32::to_ne_bytes)
            .concat(),
    );
    assert_eq!(pass.parameters, expected);
}

#[test]
fn studio_compatibility_witness_preserves_combined_motion_and_hidden_color() {
    let square = (1..=9).flat_map(|v| [v; 4]).collect::<Vec<u8>>();
    let map = AffineWarp::from_centered_transform([3, 3], [0., 1.], 1., 90.).unwrap();
    assert_eq!(map, AffineWarp::new([0., 1., -1.], [-1., 0., 2.]));
    assert_eq!(
        warp_rgba8_affine(&square, 3, 3, map).unwrap(),
        [0, 0, 0, 7, 4, 1, 8, 5, 2].map(|v| [v; 4]).concat()
    );
    let row = [40, 80, 0, 0, 120, 0, 40, 200];
    let shift = AffineWarp::from_centered_transform([2, 1], [0.5, 0.], 1., 0.).unwrap();
    assert_eq!(
        warp_rgba8_affine(&row, 2, 1, shift).unwrap(),
        [20, 40, 0, 0, 80, 40, 20, 100]
    );
    let zoom = AffineWarp::from_centered_transform([2, 1], [0.; 2], 2., 0.).unwrap();
    assert_eq!(
        warp_rgba8_affine(&row, 2, 1, zoom).unwrap(),
        [60, 60, 10, 50, 100, 20, 30, 150]
    );
}
