//! Public radial pass contract and held-out GPU readback.
#[cfg(feature = "wgpu")]
mod support;

use fluxen::algorithms::calibration::{
    LensCalibration, RadialDirection, RadialGraphError, RadialWarp,
};
use fluxen::graph::{Pass, RenderGraph};
use fluxen::prelude::{TextureDesc, TextureUsage};

const LENS: LensCalibration = LensCalibration {
    extent: [3, 3],
    principal_px: [1.5, 1.5],
    focal_px: 1.,
    k1: 8. / 27.,
};

fn input(width: u32, height: u32) -> TextureDesc {
    TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
    )
}

#[test]
fn one_pass_preserves_extent_and_encodes_direction() {
    for (direction, tag) in [
        (RadialDirection::Undistort, 0),
        (RadialDirection::Redistort, 1),
    ] {
        let mut graph = RenderGraph::new();
        let source = graph.import_texture(input(17, 9)).unwrap();
        let lens = LensCalibration {
            extent: [17, 9],
            principal_px: [8.5, 4.5],
            focal_px: 16.,
            k1: -0.25,
        };
        let output = RadialWarp { lens, direction }
            .add_to_graph(&mut graph, source)
            .unwrap();
        let plan = graph.finish().unwrap();
        assert_eq!(plan.textures().len(), 2);
        assert_eq!(plan.textures()[0].desc, input(17, 9));
        assert_eq!(plan.textures()[1].id, output);
        assert_eq!(
            plan.textures()[1].desc,
            TextureDesc::rgba8_2d(17, 9, TextureUsage::SAMPLED | TextureUsage::STORAGE)
        );
        let [Pass::Compute(pass)] = plan.passes() else {
            panic!("expected one pass")
        };
        assert_eq!(pass.shader.as_str(), "fluxen.warp.radial.v1");
        assert_eq!(pass.reads, [source]);
        assert_eq!(pass.writes, [output]);
        assert_eq!(pass.workgroups, [2, 1, 1]);
        let mut expected: Vec<_> = [17_u32, 9, tag, 0]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect();
        expected.extend(
            [8.5_f32, 4.5, -1. / 1024., 0.]
                .into_iter()
                .flat_map(f32::to_ne_bytes),
        );
        assert_eq!(pass.parameters, expected);
        let shader = plan.shader_source(&pass.shader).unwrap();
        assert!(shader.contains("@workgroup_size(16, 16, 1)"));
        assert!(shader.contains("rgba8unorm"));
    }
}

#[test]
fn rejects_precision_and_extent_mismatches_before_allocating_output() {
    let mut graph = RenderGraph::new();
    let source = graph.import_texture(input(3, 3)).unwrap();
    let direction = RadialDirection::Redistort;
    for lens in [
        LensCalibration { k1: -0.07, ..LENS },
        LensCalibration { k1: 2.1, ..LENS },
        LensCalibration { k1: 1e-60, ..LENS },
        LensCalibration {
            principal_px: [0., 1.5],
            ..LENS
        },
    ] {
        assert!(matches!(
            RadialWarp { lens, direction }.add_to_graph(&mut graph, source),
            Err(RadialGraphError::Precision)
        ));
    }
    let lens = LensCalibration {
        extent: [2, 3],
        ..LENS
    };
    assert!(matches!(
        RadialWarp { lens, direction }.add_to_graph(&mut graph, source),
        Err(RadialGraphError::ExtentMismatch)
    ));
    let output = RadialWarp {
        lens: LENS,
        direction,
    }
    .add_to_graph(&mut graph, source)
    .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures().len(), 2);
    assert_eq!(plan.textures()[1].id, output);
    assert_eq!(plan.passes().len(), 1);
}

#[cfg(feature = "wgpu")]
#[test]
fn held_out_pixels_match_analytic_coverage_in_both_directions() {
    use fluxen::graph::GraphSession;
    use fluxen::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};

    let black = [0; 4];
    let corner = [128, 0, 0, 160];
    let center = [64, 128, 192, 240];
    let axis = [11, 22, 33, 41];
    let diagonal = [4, 8, 12, 15];
    let plate = [
        corner, black, black, black, center, black, black, black, black,
    ];
    // The outward corner leaves (11/27)^2 of the original tap.
    // In reverse, the ideal corner offsets are 3/4 on each axis.
    // The axial inverse lies between 0.83036 and 0.83037.
    for (direction, expected) in [
        (
            RadialDirection::Undistort,
            [
                [21, 0, 0, 27],
                black,
                black,
                black,
                center,
                black,
                black,
                black,
                black,
            ],
        ),
        (
            RadialDirection::Redistort,
            [
                [76, 8, 12, 105],
                axis,
                diagonal,
                axis,
                center,
                axis,
                diagonal,
                axis,
                diagonal,
            ],
        ),
    ] {
        let image = input(3, 3);
        let mut graph = RenderGraph::new();
        let source = graph.import_texture(image).unwrap();
        let output = RadialWarp {
            lens: LENS,
            direction,
        }
        .add_to_graph(&mut graph, source)
        .unwrap();
        let Some(mut session) =
            support::session_or_skip(GraphSession::for_frames(graph, source, output, 1))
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
        let gpu = session.process(frame, plate.concat()).unwrap();
        println!("{direction:?} {:?}", session.adapter_identity());
        assert_eq!(gpu.pixels, expected.as_flattened(), "{direction:?}");
    }
}

#[test]
fn exact_radius_limits_are_inclusive() {
    for k1 in [-0.0625, 2.] {
        let lens = LensCalibration { k1, ..LENS };
        let warp = RadialWarp {
            lens,
            direction: RadialDirection::Redistort,
        };
        warp.validate_gpu().unwrap();
        let beyond = LensCalibration {
            k1: k1 * (1. + 1e-8),
            ..lens
        };
        assert!(matches!(
            RadialWarp {
                lens: beyond,
                ..warp
            }
            .validate_gpu(),
            Err(RadialGraphError::Precision)
        ));
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn signed_off_axis_grid_matches_an_independent_f64_oracle() {
    use fluxen::graph::GraphSession;
    use fluxen::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};

    let image = input(17, 9);
    let mut pixels = Vec::new();
    for y in 0..9 {
        for x in 0..17 {
            pixels.extend([x * 13, y * 31, (x + y) * 9, if x == 0 { 0 } else { 221 }]);
        }
    }
    for k1 in [-0.25, 0., 0.5] {
        for direction in [RadialDirection::Undistort, RadialDirection::Redistort] {
            let lens = LensCalibration {
                extent: [17, 9],
                principal_px: [7.25, 4.75],
                focal_px: 16.,
                k1,
            };
            let mut graph = RenderGraph::new();
            let source = graph.import_texture(image).unwrap();
            let output = RadialWarp { lens, direction }
                .add_to_graph(&mut graph, source)
                .unwrap();
            let Some(mut session) =
                support::session_or_skip(GraphSession::for_frames(graph, source, output, 1))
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
            let result = session.process(frame, pixels.clone()).unwrap();
            assert_eq!(result.pixels.len(), pixels.len());
            if k1 == 0. {
                assert_eq!(result.pixels, pixels);
                continue;
            }
            for (index, rgba) in result.pixels.chunks_exact(4).enumerate() {
                let x = (index % 17) as f64;
                let y = (index / 17) as f64;
                let dx = x - 6.75;
                let dy = y - 4.25;
                let r = dx.hypot(dy);
                let a = k1 / 256.;
                // Solve for the source radius directly by Newton iteration.
                let mut source = r + a * r.powi(3);
                if direction == RadialDirection::Redistort {
                    source = r;
                    for _ in 0..12 {
                        source -=
                            (source + a * source.powi(3) - r) / (1. + 3. * a * source.powi(2));
                    }
                    assert!((source + a * source.powi(3) - r).abs() < 1e-12);
                }
                let sx = 6.75 + dx * source / r;
                let sy = 4.25 + dy * source / r;
                let mut expected = [0.; 4];
                // Integrate the separable tent over all actual source pixels.
                for (n, sample) in pixels.chunks_exact(4).enumerate() {
                    let wx = (1. - (sx - (n % 17) as f64).abs()).max(0.);
                    let wy = (1. - (sy - (n / 17) as f64).abs()).max(0.);
                    for channel in 0..4 {
                        expected[channel] += wx * wy * f64::from(sample[channel]);
                    }
                }
                for channel in 0..4 {
                    let want = expected[channel].round() as u8;
                    assert!(
                        rgba[channel].abs_diff(want) <= 1,
                        "k1={k1} {direction:?} ({x},{y}) channel {channel}: {} vs {want}",
                        rgba[channel]
                    );
                }
            }
        }
    }
}
