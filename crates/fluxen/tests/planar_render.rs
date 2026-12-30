#![cfg(feature = "wgpu")]

mod support;

use fluxen::{
    algorithms::{PlanarDirection, PlanarFit, PlanarPair, warp_rgba8_projective},
    graph::{GraphSession, ProjectiveWarpNode, RenderGraph},
    prelude::{
        AlphaMode, ColorMetadata, ColorSpace, FrameDesc, TextureDesc, TextureUsage, Timestamp,
    },
};

#[test]
fn fitted_motion_samples_in_both_directions_with_transparent_borders() {
    let pairs = [
        ([24., 24.], [26., 420. / 19.]),
        ([72., 24.], [74., 500. / 21.]),
        ([72., 56.], [74., 380. / 7.]),
        ([24., 56.], [26., 1060. / 19.]),
        ([36., 33.], [506. / 13., 1240. / 39.]),
        ([57., 47.], [4., 74.]),
        ([58., 31.], [83., 3.]),
    ];
    let observations: Vec<_> = pairs
        .into_iter()
        .enumerate()
        .map(|(id, (reference, current))| PlanarPair {
            id: id as u64,
            reference,
            current,
        })
        .collect();
    let fit = PlanarFit::estimate(&observations, 0.25).unwrap();
    assert_eq!(fit.inlier_count(), 5);
    for (direction, [sx, sy], row, left, pair, edge, alpha) in [
        (
            PlanarDirection::CurrentToReference,
            [48, 40],
            39,
            51,
            [160, 39],
            95,
            171,
        ),
        (
            PlanarDirection::ReferenceToCurrent,
            [51, 39],
            40,
            47,
            [40, 160],
            1,
            58,
        ),
    ] {
        let warp = fit.warp(direction, [97, 81]).unwrap();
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
        println!("{direction:?} {:?}", session.adapter_identity());
        let mut expected = vec![0; 97 * 81];
        expected[row * 97 + left..row * 97 + left + 2].copy_from_slice(&pair);
        for (backend, pixels) in [("host", host), ("GPU", gpu.pixels)] {
            assert_eq!(pixels.len(), expected.len() * 4);
            for (i, (pixel, want)) in pixels.as_chunks::<4>().0.iter().zip(&expected).enumerate() {
                assert_eq!(
                    &pixel[..3],
                    &[*want, 0, 0],
                    "{direction:?} {backend} at ({},{})",
                    i % 97,
                    i / 97
                );
            }
            assert_eq!(
                pixels[4 * (40 * 97 + edge) + 3],
                alpha,
                "{direction:?} {backend} at edge {edge}"
            );
        }
    }
}
