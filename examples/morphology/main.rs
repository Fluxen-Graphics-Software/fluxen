use std::{
    fs,
    path::{Path, PathBuf},
};

use motionforge::graph::MorphologyNode;
use motionforge::{
    AlphaMode, BinaryMorphologyConfig, ColorMetadata, ColorSpace, Error, FrameEnvelope,
    FramePayload, FrameRate, FrameSink, FrameWriter, GraphSession, ImageBuffer,
    MorphologyOperation, MorphologyRadius, MorphologyTransform, Output, RenderGraph, Result,
    SequenceFormat,
};

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("morphology");
    let input_dir = root.join("input");
    let output_dir = root.join("output");
    fs::create_dir_all(&input_dir)?;
    fs::create_dir_all(&output_dir)?;

    let width = 7;
    let height = 5;
    let pixels = fixture(width, height);
    write_sequence(
        &input_dir.join("frame-%03d.png"),
        pixels.clone(),
        width,
        height,
    )?;

    let config = BinaryMorphologyConfig::new(128, MorphologyRadius::square(1).unwrap());
    let transforms = [
        (
            "dilate",
            MorphologyTransform::Primitive(MorphologyOperation::Dilate),
        ),
        (
            "erode",
            MorphologyTransform::Primitive(MorphologyOperation::Erode),
        ),
        ("opening", MorphologyTransform::Opening),
        ("closing", MorphologyTransform::Closing),
        ("gradient", MorphologyTransform::Gradient),
        ("top-hat", MorphologyTransform::TopHat),
        ("black-hat", MorphologyTransform::BlackHat),
    ];

    for (name, transform) in transforms {
        let image = ImageBuffer::rgba8(width, height, pixels.clone(), color())?;
        let descriptor = image.as_frame_desc();
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(descriptor.image)
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        graph
            .add_upload(input, pixels.clone())
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        let output = graph
            .attach(MorphologyNode::with_transform(
                input,
                config.into(),
                transform,
            ))
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        let mut session = GraphSession::new(graph, input, output, 1)
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        let processed = session
            .process(descriptor, pixels.clone())
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        assert_semantics(name, &processed.pixels);
        write_sequence(
            &output_dir.join(format!("{name}-%03d.png")),
            processed.pixels,
            width,
            height,
        )?;
    }

    println!("generated binary morphology graph fixtures and outputs");
    Ok(())
}

fn color() -> ColorMetadata {
    ColorMetadata {
        color_space: ColorSpace::Srgb,
        alpha_mode: AlphaMode::Opaque,
    }
}

fn fixture(width: u32, height: u32) -> Vec<u8> {
    let mut pixels = vec![0; (width * height * 4) as usize];
    for y in 1..4 {
        for x in 2..5 {
            if !(x == 3 && y == 2) {
                set_pixel(&mut pixels, width, x, y, 255);
            }
        }
    }
    set_pixel(&mut pixels, width, 0, 0, 255);
    pixels
}

fn assert_semantics(name: &str, pixels: &[u8]) {
    let isolated = pixels[0];
    let hole = pixels[((2 * 7 + 3) * 4) as usize];
    match name {
        "dilate" => assert_eq!(pixels[((7 + 1) * 4) as usize], 255),
        "erode" | "opening" => assert_eq!(isolated, 0),
        "closing" => assert_eq!(hole, 255),
        "gradient" | "top-hat" | "black-hat" => {
            assert!(pixels.as_chunks::<4>().0.iter().any(|pixel| pixel[0] != 0));
        }
        _ => unreachable!(),
    }
}

fn set_pixel(pixels: &mut [u8], width: u32, x: u32, y: u32, value: u8) {
    let index = ((y * width + x) * 4) as usize;
    pixels[index..index + 4].copy_from_slice(&[value, value, value, 255]);
}

fn write_sequence(pattern: &Path, pixels: Vec<u8>, width: u32, height: u32) -> Result<()> {
    let image = ImageBuffer::rgba8(width, height, pixels, color())?;
    let envelope = FrameEnvelope::new(0, 0.0, FramePayload::Packed(image))?;
    let mut writer = FrameWriter::open(Output::Sequence {
        pattern: pattern.to_path_buf(),
        format: SequenceFormat::Png,
        frame_rate: FrameRate::new(1, 1)?,
        start_number: 1,
    })?;
    writer.write_envelope(&envelope)?;
    writer.finish()?;
    Ok(())
}
