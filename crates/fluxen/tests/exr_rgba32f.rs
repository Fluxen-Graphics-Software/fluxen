#![cfg(feature = "ffmpeg")]

use fluxen::io::{
    Error, ExrReadLimits, ExrSampleType, ImageChannel, ImageDocument, ImageLayer, PlaneSelection,
};

const RGBA: [&str; 4] = ["R", "G", "B", "A"];

fn layers() -> ImageDocument {
    let channel = |name, precision, values| ImageChannel::new(name, precision, values);
    let first = ImageLayer::new(
        "z-first",
        2,
        1,
        vec![
            channel("R", ExrSampleType::Float, vec![-2., 5.]),
            channel("G", ExrSampleType::Half, vec![0.25, 0.5]),
            channel("B", ExrSampleType::Float, vec![3., -1.]),
            channel("A", ExrSampleType::Float, vec![0., 1.5]),
        ],
    );
    let second = ImageLayer::new(
        "a-second",
        2,
        1,
        vec![
            channel("beauty.red", ExrSampleType::Float, vec![7., -4.]),
            channel("matte", ExrSampleType::Half, vec![0.125, 0.75]),
        ],
    );
    ImageDocument::new(2, 1, vec![first, second]).unwrap()
}

#[test]
fn selection_preserves_layer_order_repeated_channels_and_unclipped_alpha() {
    let document = layers();
    assert_eq!(
        document.select_rgba32f("", RGBA).unwrap(),
        [[-2., 0.25, 3., 0.], [5., 0.5, -1., 1.5]]
    );
    assert_eq!(
        document
            .select_rgba32f("z-first", ["G", "G", "R", ""])
            .unwrap(),
        [[0.25, 0.25, -2., 1.], [0.5, 0.5, 5., 1.]]
    );
    assert_eq!(
        document
            .select_rgba32f("a-second", ["matte", "beauty.red", "matte", "matte"])
            .unwrap(),
        [[0.125, 7., 0.125, 0.125], [0.75, -4., 0.75, 0.75]]
    );
    assert_eq!(
        document
            .select_rgba32f("a-second", ["beauty.red", "beauty.red", "beauty.red", ""])
            .unwrap(),
        [[7., 7., 7., 1.], [-4., -4., -4., 1.]]
    );
    assert!(
        document
            .select_plane(PlaneSelection::new("z-first", ["G", "G"]))
            .is_err()
    );
    assert_eq!(document, layers());
}

#[test]
fn invalid_selection_or_storage_returns_an_error_without_partial_pixels() {
    let mut document = layers();
    for (layer, channels) in [
        ("missing", RGBA),
        ("Z-first", RGBA),
        ("z-first", ["R", "", "B", ""]),
        ("z-first", ["R", "G", "B", "missing"]),
        ("a-second", RGBA),
    ] {
        assert!(matches!(
            document.select_rgba32f(layer, channels),
            Err(Error::InvalidArgument(_))
        ));
    }
    document.layers[0].channels[0].samples.pop();
    assert!(document.select_rgba32f("", RGBA).is_err());
    let mut document = layers();
    document.layers[0].channels[0].samples[1] = f32::NAN;
    assert!(document.select_rgba32f("", RGBA).is_err());
    let mut document = layers();
    document.layers[1].width = 3;
    assert!(document.select_rgba32f("a-second", RGBA).is_err());
    document.layers.clear();
    assert!(document.select_rgba32f("", RGBA).is_err());
}

#[test]
fn packing_rejects_bad_extent_length_and_nonfinite_values() {
    for (width, height) in [(0, 1), (1, 0), (1, 2), (u32::MAX, u32::MAX)] {
        assert!(ImageDocument::from_rgba32f("beauty", width, height, &[[0.; 4]]).is_err());
    }
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(ImageDocument::from_rgba32f("beauty", 1, 1, &[[1., 2., 3., value]]).is_err());
    }
}

#[test]
fn packed_beauty_roundtrips_exact_signed_hdr_and_hidden_rgb() {
    let pixels = [
        [-2., 1.25, 4.000_976_6, 0.],
        [0.125, 0.5, 0.25, 1.5],
        [0., -1., 3., 0.75],
        [9., 2., -8., -0.25],
    ];
    let document = ImageDocument::from_rgba32f("beauty", 2, 2, &pixels).unwrap();
    assert_eq!(document.layers.len(), 1);
    let layer = &document.layers[0];
    assert_eq!(layer.name, "beauty");
    assert_eq!(layer.channels.len(), 4);
    for (name, values) in [
        ("R", [-2., 0.125, 0., 9.]),
        ("G", [1.25, 0.5, -1., 2.]),
        ("B", [4.000_976_6, 0.25, 3., -8.]),
        ("A", [0., 1.5, 0.75, -0.25]),
    ] {
        let channel = layer.channels.iter().find(|c| c.name == name).unwrap();
        assert_eq!(channel.sample_type, ExrSampleType::Float);
        assert_eq!(channel.samples, values);
    }
    let dir = std::env::temp_dir().join(format!("fluxen-rgba-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("beauty.exr");
    document.write(&path).unwrap();
    let decoded = ImageDocument::read_with_limits(&path, ExrReadLimits::new(4, 4)).unwrap();
    std::fs::remove_file(&path).unwrap();
    std::fs::remove_dir(&dir).unwrap();
    assert_eq!(decoded.select_rgba32f("beauty", RGBA).unwrap(), pixels);
}
