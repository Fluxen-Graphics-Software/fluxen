//! Retained flat EXR templates and atomic RGB replacement through the facade.
#![cfg(feature = "ffmpeg")]

use fluxen::io::{
    Error, ExrReadHeader, ExrReadLimits, ExrSampleType, ImageChannel, ImageDocument, ImageLayer,
    ImageMetadata, exr_template_payload_bytes, pack_rgba32f,
};

fn header(width: u32, height: u32, channels: usize) -> ExrReadHeader {
    ExrReadHeader {
        width,
        height,
        layers: 1,
        channels,
        samples: u64::from(width) * u64::from(height) * channels as u64,
    }
}

#[test]
fn retained_template_budget_covers_direct_and_graph_peaks() {
    let h = header(17, 3, 8);
    assert_eq!(exr_template_payload_bytes(h, 0), Some(3264));
    assert_eq!(exr_template_payload_bytes(h, 1), Some(9040));
    assert_eq!(exr_template_payload_bytes(h, 2), Some(10_112));
    assert_eq!(exr_template_payload_bytes(header(1, 1, 3), 0), Some(44));
    assert_eq!(exr_template_payload_bytes(header(1, 1, 3), 1), Some(860));
    assert_eq!(
        exr_template_payload_bytes(header(4096, 2048, 8), 1),
        Some(1_207_959_808)
    );
    assert_eq!(exr_template_payload_bytes(h, u64::MAX), None);
    for invalid in [
        header(0, 1, 3),
        header(1, 0, 3),
        header(1, 1, 2),
        ExrReadHeader { layers: 0, ..h },
        ExrReadHeader { layers: 9, ..h },
        ExrReadHeader { samples: 1, ..h },
        ExrReadHeader {
            width: u32::MAX,
            height: u32::MAX,
            layers: 1,
            channels: 8,
            samples: u64::MAX,
        },
        ExrReadHeader {
            width: 1,
            height: 1,
            layers: 1,
            channels: usize::MAX,
            samples: usize::MAX as u64,
        },
    ] {
        assert_eq!(exr_template_payload_bytes(invalid, 0), None);
    }
}

fn template() -> ImageDocument {
    use ExrSampleType::{Float, Half};
    let layer = ImageLayer::new(
        "beauty",
        2,
        1,
        vec![
            ImageChannel::new("red", Float, vec![1., 2.]),
            ImageChannel::new("green", Half, vec![3., 4.]),
            ImageChannel::new("blue", Float, vec![5., 6.]),
            ImageChannel::new("coverage", Float, vec![-0., 0.75]),
            ImageChannel::new("Z", Float, vec![-0., 8.]),
        ],
    );
    let data = ImageLayer::new(
        "utility",
        2,
        1,
        vec![
            ImageChannel::new("Z", Float, vec![100., -42.]),
            ImageChannel::new("matte", Half, vec![-0., 0.5]),
        ],
    );
    ImageDocument::new(2, 1, vec![layer, data])
        .unwrap()
        .with_metadata(ImageMetadata {
            owner: Some("Template owner".into()),
            comments: Some("Preserve other channels".into()),
            pixel_aspect: 1.25,
        })
}

fn words(doc: &ImageDocument) -> Vec<u32> {
    doc.layers
        .iter()
        .flat_map(|layer| &layer.channels)
        .flat_map(|channel| channel.samples.iter().map(|sample| sample.to_bits()))
        .collect()
}

#[test]
fn rgb_replacement_keeps_original_alpha_and_other_layers_through_file_io() {
    let mut doc = template();
    let pixels = [[-2., -0., 9., 0.5], [0.125, 65504., -3., 0.]];
    let bytes = pack_rgba32f(2, 1, &pixels).unwrap();
    doc.replace_rgb32f("beauty", ["red", "green", "blue"], 2, 1, &bytes)
        .unwrap();
    let path = std::env::temp_dir().join(format!("fluxen-template-{}.exr", std::process::id()));
    doc.write_scanlines(&path).unwrap();
    let loaded = ImageDocument::read_with_limits(&path, ExrReadLimits::new(2, 7)).unwrap();
    std::fs::remove_file(path).unwrap();
    let original = template();
    assert_eq!(loaded.metadata, original.metadata);
    assert_eq!(loaded.layers.len(), 2);
    assert_eq!(loaded.layers[1], original.layers[1]);
    assert_eq!(loaded.layers[0].channels.len(), 5);
    for (current, before) in loaded.layers[0]
        .channels
        .iter()
        .zip(&original.layers[0].channels)
    {
        assert_eq!(current.name, before.name);
        assert_eq!(current.sample_type, before.sample_type);
        if matches!(current.name.as_str(), "coverage" | "Z") {
            assert_eq!(
                current
                    .samples
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                before
                    .samples
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }
    assert_eq!(words(&loaded), words(&doc));
    let actual = loaded
        .select_rgba32f("beauty", ["red", "green", "blue", "coverage"])
        .unwrap();
    assert_eq!(actual, [[-2., -0., 9., -0.], [0.125, 65504., -3., 0.75]]);
    assert_eq!(actual[0][1].to_bits(), (-0.0_f32).to_bits());
}

#[test]
fn invalid_last_destination_or_alpha_leaves_every_sample_unchanged() {
    let mut doc = template();
    let before = doc.clone();
    let valid = pack_rgba32f(2, 1, &[[7., 8., 9., 0.]; 2]).unwrap();
    for channels in [
        ["red", "blue", "missing"],
        ["red", "blue", "red"],
        ["red", "green", ""],
    ] {
        assert!(
            doc.replace_rgb32f("beauty", channels, 2, 1, &valid)
                .is_err()
        );
    }
    let rgb = ["red", "blue", "green"];
    let overflow = pack_rgba32f(2, 1, &[[7., 8., 65536., 1.]; 2]).unwrap();
    assert!(matches!(
        doc.replace_rgb32f("beauty", rgb, 2, 1, &overflow),
        Err(Error::InvalidArgument(_))
    ));
    assert!(doc.replace_rgb32f("missing", rgb, 2, 1, &valid).is_err());
    assert!(doc.replace_rgb32f("beauty", rgb, 1, 2, &valid).is_err());
    assert!(
        doc.replace_rgb32f("beauty", rgb, 2, 1, &valid[..31])
            .is_err()
    );
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bytes = valid.clone();
        bytes[28..32].copy_from_slice(&invalid.to_ne_bytes());
        assert!(doc.replace_rgb32f("beauty", rgb, 2, 1, &bytes).is_err());
    }
    assert_eq!(doc, before);
    assert_eq!(words(&doc), words(&before));
}
