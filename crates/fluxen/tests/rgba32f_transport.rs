#![cfg(feature = "ffmpeg")]

use fluxen::io::{Error, ImagePlane, pack_rgba32f, unpack_rgba32f};

const PIXELS: [[f32; 4]; 2] = [[-2., 0.5, 4.000_976_6, -0.0], [1., -1., 0.25, 1.5]];

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|word| word.to_ne_bytes()).collect()
}

#[test]
fn native_words_keep_signed_hdr_hidden_rgb_and_unclipped_alpha() {
    let expected = words(&[
        0xc000_0000,
        0x3f00_0000,
        0x4080_0800,
        0x8000_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x3e80_0000,
        0x3fc0_0000,
    ]);
    let packed = pack_rgba32f(2, 1, &PIXELS).unwrap();
    assert_eq!(packed, expected);
    let decoded = unpack_rgba32f(2, 1, &expected).unwrap();
    assert_eq!(decoded.len(), 2);
    for (i, (actual, wanted)) in decoded.iter().zip(PIXELS).enumerate() {
        assert_eq!(
            actual.map(f32::to_bits),
            wanted.map(f32::to_bits),
            "pixel {i}"
        );
    }
    let plane = ImagePlane::from_rgba32_float_bytes(2, 1, ["R", "G", "B", "A"], &expected).unwrap();
    assert_eq!(plane.rgba32_float_bytes(), expected);
}

#[test]
fn byte_counts_and_extents_are_checked_before_allocation() {
    for (w, h) in [(0, 1), (1, 0), (u32::MAX, u32::MAX), (2, 2)] {
        assert!(matches!(
            pack_rgba32f(w, h, &PIXELS),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            unpack_rgba32f(w, h, &[0; 32]),
            Err(Error::InvalidArgument(_))
        ));
    }
    assert!(pack_rgba32f(0, 0, &[]).is_err());
    assert!(unpack_rgba32f(0, 0, &[]).is_err());
    assert!(pack_rgba32f(2, 1, &PIXELS[..1]).is_err());
    assert!(pack_rgba32f(1, 1, &PIXELS).is_err());
    for length in [0, 15, 16, 31, 33, 48] {
        assert!(
            unpack_rgba32f(2, 1, &vec![0; length]).is_err(),
            "{length} bytes"
        );
    }
    let zero = ImagePlane::from_rgba32_float_bytes(0, 1, ["Z"], &[]).unwrap();
    assert!(zero.rgba32_float_bytes().is_empty());
}

#[test]
fn every_lane_is_checked_even_for_zero_alpha() {
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for lane in 0..4 {
            let mut pixels = [[0.; 4]; 2];
            pixels[1][lane] = invalid;
            assert!(pack_rgba32f(1, 2, &pixels).is_err());
            let mut bytes = [0; 32];
            let offset = 16 + lane * 4;
            bytes[offset..offset + 4].copy_from_slice(&invalid.to_ne_bytes());
            assert!(unpack_rgba32f(1, 2, &bytes).is_err());
        }
    }
}

#[test]
fn selected_planes_keep_padding_and_ignore_unselected_words() {
    let bytes = words(&[0xc000_0000, 0x3f00_0000, 0x7f80_0000, 0x7fc0_0000]);
    for (names, padded) in [
        (vec!["Z"], [0xc000_0000, 0, 0, 0x3f80_0000]),
        (vec!["Z", "M"], [0xc000_0000, 0x3f00_0000, 0, 0x3f80_0000]),
    ] {
        let plane = ImagePlane::from_rgba32_float_bytes(1, 1, names, &bytes).unwrap();
        assert_eq!(plane.rgba32_float_bytes(), words(&padded));
    }
    assert!(ImagePlane::from_rgba32_float_bytes(1, 1, ["Z", "M", "B"], &bytes).is_err());
    assert!(ImagePlane::from_rgba32_float_bytes(1, 1, ["Z", "Z"], &bytes).is_err());
    assert!(unpack_rgba32f(1, 1, &bytes).is_err());
}

#[cfg(feature = "wgpu")]
mod support;

#[cfg(feature = "wgpu")]
#[test]
fn float_exposure_crosses_the_upload_and_readback_boundary() {
    use fluxen::algorithms::FloatExposure;
    use fluxen::graph::{GraphSession, RenderGraph};
    use fluxen::prelude::{
        AlphaMode, ColorMetadata, ColorSpace, FrameDesc, TextureDesc, TextureUsage, Timestamp,
    };

    let image = TextureDesc::rgba32_float_2d(
        17,
        1,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    let output = FloatExposure::new(1.)
        .unwrap()
        .add_to_graph(&mut graph, input)
        .unwrap();
    let Some(mut session) =
        support::session_or_skip(GraphSession::for_frames(graph, input, output, 1))
    else {
        return;
    };
    let frame = FrameDesc {
        image,
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Straight,
        },
        index: 2,
        timestamp: Timestamp(0.5),
    };
    let mut pixels = [[-1., 0.5, 2., 0.25]; 17];
    pixels[16] = [0.125, 4.000_976_6, -2., 0.];
    session
        .submit(frame, pack_rgba32f(17, 1, &pixels).unwrap())
        .unwrap();
    let result = session.finish().unwrap().pop().unwrap();
    assert_eq!(result.descriptor.image.extent, image.extent);
    assert_eq!(result.descriptor.image.format, image.format);
    assert_eq!(result.descriptor.color, frame.color);
    let actual = unpack_rgba32f(17, 1, &result.pixels).unwrap();
    let mut expected = [[-2., 1., 4., 0.25]; 17];
    expected[16] = [0.25, 8.001_953, -4., 0.];
    assert_eq!(actual, expected);
}
