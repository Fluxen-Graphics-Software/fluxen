//! Composite two image sequences through the public Photoshop-style blend API.

use std::path::PathBuf;

use motionforge::{
    Blend, BlendEffect, BlendMode, CachePaths, EffectContext, Error, Executor, FrameRate,
    FrameSequence, FrameSink, FrameStream, FrameWriter, Input, Output, RenderGraph, Result,
    SequenceFormat, TextureDesc, TextureUsage, WgpuBackend,
};

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let background_path = root.join("blend/input/background-%03d.png");
    let foreground_path = root.join("blend/input/foreground-%03d.png");
    let output_path = root.join("blend/output/frame-%03d.png");
    let mut background = FrameSequence::open_auto(
        Input::sequence(&background_path, FrameRate::new(4, 1)?, 1),
        Some(CachePaths::from_stem(
            root.join("blend/output/background-cache"),
        )),
    )?;
    let mut foreground = FrameSequence::open_auto(
        Input::sequence(&foreground_path, FrameRate::new(4, 1)?, 1),
        Some(CachePaths::from_stem(
            root.join("blend/output/foreground-cache"),
        )),
    )?;
    let mut executor = Executor::new(
        WgpuBackend::new().map_err(|error| Error::InvalidArgument(error.to_string()))?,
    );
    let mut writer = None;
    let mut effect = BlendEffect::new(
        Blend::new(BlendMode::Screen, 0.8)
            .map_err(|error| Error::InvalidArgument(error.to_string()))?,
    );
    let mut count = 0;

    while let Some(background_frame) = background.next_envelope()? {
        let Some(foreground_frame) = foreground.next_envelope()? else {
            return Err(Error::InvalidArgument(
                "blend input sequences have different lengths".into(),
            ));
        };
        let background = background_frame.packed()?;
        let foreground = foreground_frame.packed()?;
        if background.width != foreground.width || background.height != foreground.height {
            return Err(Error::InvalidArgument(
                "blend input sequences have different dimensions".into(),
            ));
        }

        let descriptor = TextureDesc::rgba8_2d(
            background.width,
            background.height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        );
        let mut graph = RenderGraph::new();
        let background_id = graph
            .import_texture(descriptor)
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        let foreground_id = graph
            .import_texture(descriptor)
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        let mask_id = graph
            .import_texture(descriptor)
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        graph
            .add_upload(background_id, background.pixels.clone())
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        graph
            .add_upload(foreground_id, tinted_foreground(&foreground.pixels))
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        graph
            .add_upload(
                mask_id,
                alpha_gradient_mask(background.width, background.height),
            )
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        let output = effect
            .build_layers_with_mask(
                &mut EffectContext::new(&mut graph),
                background_id,
                foreground_id,
                mask_id,
            )
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        let plan = graph
            .finish()
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        let mut submission = executor
            .execute(&background_frame.descriptor()?, &plan)
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        let pixels = executor
            .backend_mut()
            .readback_rgba8(output, background.width, background.height)
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        while executor
            .poll_submission(&mut submission)
            .map_err(|error| Error::InvalidArgument(error.to_string()))?
            != motionforge::SubmissionStatus::Ready
        {
            std::thread::yield_now();
        }

        if writer.is_none() {
            writer = Some(FrameWriter::open(Output::Sequence {
                pattern: output_path.clone(),
                format: SequenceFormat::Png,
                frame_rate: FrameRate::new(4, 1)?,
                start_number: 1,
            })?);
        }
        writer
            .as_mut()
            .expect("writer initialized before writing")
            .write_envelope(&motionforge::FrameEnvelope::new(
                background_frame.index,
                background_frame.pts_seconds,
                motionforge::FramePayload::Packed(motionforge::PackedImage {
                    pixels,
                    ..background.clone()
                }),
            )?)?;
        count += 1;
    }

    if foreground.next_envelope()?.is_some() {
        return Err(Error::InvalidArgument(
            "blend input sequences have different lengths".into(),
        ));
    }
    if let Some(writer) = writer {
        writer.finish()?;
    }
    println!("blend example processed {count} frames");
    Ok(())
}

fn alpha_gradient_mask(width: u32, height: u32) -> Vec<u8> {
    let mut mask = vec![0_u8; (width * height * 4) as usize];
    for y in 0..height {
        for x in 0..width {
            let index = ((y * width + x) * 4) as usize;
            mask[index..index + 3].fill(255);
            mask[index + 3] = ((x * 255) / width.max(1)) as u8;
        }
    }
    mask
}

fn tinted_foreground(pixels: &[u8]) -> Vec<u8> {
    let (pixels, _) = pixels.as_chunks::<4>();
    pixels
        .iter()
        .flat_map(|pixel| [255, 0, 0, pixel[3]])
        .collect()
}
