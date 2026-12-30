#![cfg(feature = "ffmpeg")]

use fluxen::io::{Error, ExrReadLimits, ExrSampleType, ImageDocument, PlaneSelection};

#[test]
fn depth_readback_round_trips_as_one_float_z_channel() {
    // A 3x2 crop with misses, a value between Half steps and a distance above Half range.
    let expected = [0.0_f32, 2.0, 4.0, 1.000_000_1, 65_536.0, 0.125];
    let bytes = [
        0, 0, 0, 0, 0, 0, 0, 64, 0, 0, 128, 64, 1, 0, 128, 63, 0, 0, 128, 71, 0, 0, 0, 62,
    ];
    let doc = ImageDocument::from_depth_r32f(3, 2, &bytes).unwrap();
    let path = std::env::temp_dir().join(format!("fluxen-depth-{}.exr", std::process::id()));
    doc.write_scanlines(&path).unwrap();
    let loaded = ImageDocument::read_with_limits(&path, ExrReadLimits::new(6, 1)).unwrap();
    std::fs::remove_file(path).unwrap();
    for image in [&doc, &loaded] {
        assert_eq!((image.width, image.height), (3, 2));
        assert_eq!(image.layers.len(), 1);
        let layer = &image.layers[0];
        assert_eq!(layer.name, "depth");
        assert_eq!(layer.channels.len(), 1);
        let z = &layer.channels[0];
        assert_eq!(z.name, "Z");
        assert_eq!(z.sample_type, ExrSampleType::Float);
        assert_eq!(z.samples, expected);
        let planes = image
            .select_scalar_planes(PlaneSelection::new("depth", ["Z"]))
            .unwrap();
        assert_eq!(planes[0].pixels, bytes);
    }
}

#[test]
fn depth_rejects_invalid_extent_length_and_samples() {
    let invalid = |width, height, bytes: &[u8]| {
        assert!(matches!(
            ImageDocument::from_depth_r32f(width, height, bytes),
            Err(Error::InvalidArgument(_))
        ));
    };
    invalid(0, 1, &[]);
    invalid(1, 0, &[]);
    invalid(u32::MAX, u32::MAX, &[]);
    invalid(u32::MAX, 2, &[0; 4]);
    for len in [0, 3, 5, 8] {
        invalid(1, 1, &[0; 8][..len]);
    }
    for value in [
        -1.0_f32,
        -f32::MIN_POSITIVE,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        invalid(2, 1, &[0.0_f32.to_le_bytes(), value.to_le_bytes()].concat());
    }
    let zero = ImageDocument::from_depth_r32f(1, 1, &(-0.0_f32).to_le_bytes()).unwrap();
    assert_eq!(
        zero.layers[0].channels[0].samples[0].to_bits(),
        (-0.0_f32).to_bits()
    );
}
