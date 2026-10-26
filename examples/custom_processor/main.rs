use std::path::PathBuf;

use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, EffectChain, FrameEnvelope, FramePayload, FrameProcessor,
    FrameRate, FrameSink, FrameWriter, ImageBuffer, Output, Pipeline, Result, SequenceFormat,
};

#[derive(Default)]
struct InvertProcessor;

impl FrameProcessor for InvertProcessor {
    type Error = std::convert::Infallible;

    fn process(
        &mut self,
        mut input: ImageBuffer,
        _effects: &mut EffectChain,
    ) -> std::result::Result<ImageBuffer, Self::Error> {
        for pixel in input.pixels.as_chunks_mut::<4>().0 {
            pixel[0] = 255 - pixel[0];
            pixel[1] = 255 - pixel[1];
            pixel[2] = 255 - pixel[2];
        }
        Ok(input)
    }
}

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let width = 320;
    let height = 180;
    let input = ImageBuffer::rgba8(width, height, gradient(width, height), color())?;
    let mut pipeline = Pipeline::new(InvertProcessor);
    let output = match pipeline.process(input) {
        Ok(output) => output,
        Err(error) => match error {},
    };

    let frame = FrameEnvelope::new(0, 0.0, FramePayload::Packed(output))?;
    let mut writer = FrameWriter::open(Output::Sequence {
        pattern: root.join("custom_processor/output/frame-%03d.png"),
        format: SequenceFormat::Png,
        frame_rate: FrameRate::new(1, 1)?,
        start_number: 1,
    })?;
    writer.write_envelope(&frame)?;
    writer.finish()?;
    println!("processed one frame through a user-defined FrameProcessor");
    Ok(())
}

fn color() -> ColorMetadata {
    ColorMetadata {
        color_space: ColorSpace::Srgb,
        alpha_mode: AlphaMode::Opaque,
    }
}

fn gradient(width: u32, height: u32) -> Vec<u8> {
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            pixels.extend_from_slice(&[
                (x * 255 / (width - 1)) as u8,
                (y * 255 / (height - 1)) as u8,
                96,
                255,
            ]);
        }
    }
    pixels
}
