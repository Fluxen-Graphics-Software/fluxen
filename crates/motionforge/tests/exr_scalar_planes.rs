#![cfg(feature = "ffmpeg")]

use motionforge::PixelFormat;
use motionforge::io::{ExrSampleType, ImageChannel, ImageDocument, ImageLayer, PlaneSelection};

fn path(label: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "motionforge-exr-scalar-{label}-{}.exr",
        std::process::id()
    ))
}

fn input_document() -> ImageDocument {
    ImageDocument::new(
        2,
        2,
        vec![ImageLayer::new(
            "beauty",
            2,
            2,
            vec![
                ImageChannel::new("Z", ExrSampleType::Half, vec![0.1, 0.3, -0.7, 2.1]),
                ImageChannel::new(
                    "confidence",
                    ExrSampleType::Float,
                    vec![0.125, 0.25, 0.5, 1.0],
                ),
                ImageChannel::new("untouched", ExrSampleType::Half, vec![1.5, -2.0, 3.25, 0.0]),
            ],
        )],
    )
    .unwrap()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

#[test]
fn mixed_scalar_extraction_preserves_selection_order_and_half_quantization() {
    let source_path = path("extract");
    input_document().write(&source_path).unwrap();
    let document = ImageDocument::read(&source_path).unwrap();
    let _ = std::fs::remove_file(source_path);

    let planes = document
        .select_scalar_planes(PlaneSelection::new("beauty", ["confidence", "Z"]))
        .unwrap();

    assert_eq!(planes.len(), 2);
    assert_eq!(planes[0].channel_name, "confidence");
    assert_eq!(planes[0].width, 2);
    assert_eq!(planes[0].height, 2);
    assert_eq!(planes[0].format, PixelFormat::R32Float);
    assert_eq!(planes[0].pixels, f32_bytes(&[0.125, 0.25, 0.5, 1.0]));
    assert_eq!(planes[1].channel_name, "Z");
    assert_eq!(planes[1].width, 2);
    assert_eq!(planes[1].height, 2);
    assert_eq!(planes[1].format, PixelFormat::R16Float);
    assert_eq!(
        planes[1].pixels,
        [0x2e66_u16, 0x34cd, 0xb99a, 0x4033]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>()
    );
}

#[test]
fn scalar_replacement_round_trips_mixed_types_and_preserves_unselected_channel() {
    let source_path = path("replace-source");
    let output_path = path("replace-output");
    input_document().write(&source_path).unwrap();
    let mut document = ImageDocument::read(&source_path).unwrap();
    let _ = std::fs::remove_file(source_path);
    let untouched_before = document.layers[0]
        .channels
        .iter()
        .find(|channel| channel.name == "untouched")
        .unwrap()
        .clone();

    let mut planes = document
        .select_scalar_planes(PlaneSelection::new("beauty", ["Z", "confidence"]))
        .unwrap();
    planes[0].pixels = [0x3c00_u16, 0xc000, 0x4300, 0x3800]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    planes[1].pixels = f32_bytes(&[-4.0, 0.25, 2.0, 16.0]);

    document.replace_scalar_plane("beauty", &planes[0]).unwrap();
    document.replace_scalar_plane("beauty", &planes[1]).unwrap();
    document.write(&output_path).unwrap();
    let loaded = ImageDocument::read(&output_path).unwrap();
    let _ = std::fs::remove_file(output_path);

    let channels = &loaded.layers[0].channels;
    let z = channels.iter().find(|channel| channel.name == "Z").unwrap();
    assert_eq!(z.sample_type, ExrSampleType::Half);
    assert_eq!(z.samples, vec![1.0, -2.0, 3.5, 0.5]);
    let confidence = channels
        .iter()
        .find(|channel| channel.name == "confidence")
        .unwrap();
    assert_eq!(confidence.sample_type, ExrSampleType::Float);
    assert_eq!(confidence.samples, vec![-4.0, 0.25, 2.0, 16.0]);
    assert_eq!(
        channels
            .iter()
            .map(|channel| channel.name.as_str())
            .collect::<Vec<_>>(),
        vec!["Z", "confidence", "untouched"]
    );
    assert_eq!(
        channels
            .iter()
            .find(|channel| channel.name == "untouched")
            .unwrap(),
        &untouched_before
    );
}

#[test]
fn scalar_replacement_rejects_bad_format_length_and_extent_without_mutation() {
    let mut document = input_document();
    let original = document.clone();
    let mut plane = document
        .select_scalar_planes(PlaneSelection::new("beauty", ["Z"]))
        .unwrap()
        .remove(0);

    plane.format = PixelFormat::R32Float;
    assert!(document.replace_scalar_plane("beauty", &plane).is_err());
    assert_eq!(document, original);

    plane.format = PixelFormat::R16Float;
    plane.pixels.pop();
    assert!(document.replace_scalar_plane("beauty", &plane).is_err());
    assert_eq!(document, original);

    plane.pixels.push(0);
    plane.width = 1;
    assert!(document.replace_scalar_plane("beauty", &plane).is_err());
    assert_eq!(document, original);
}
