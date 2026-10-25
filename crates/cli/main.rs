//! Command line front end for MotionForge.

mod args;

use args::{Cli, Command, EffectArgs};
use clap::Parser;
use motionforge::CachePaths;
use motionforge::{
    EffectChain, Error, Executor, Frame, FrameRate, FrameSequence, FrameSink, FrameStream,
    GaussianBlur, GaussianBlurEffect, Input, Output, RenderGraph, Result, SequenceFormat,
    SobelEffect, VideoCodec, WgpuBackend,
};

fn main() -> Result<()> {
    let command = Cli::parse().command;
    let (input, output_frame_rate, output_start_number, cache_stem, output, effect_args) =
        match command {
            Command::Video {
                input,
                cache_stem,
                output,
                effects,
            } => (
                Input::video(input),
                FrameRate::new(30, 1)?,
                0,
                cache_stem,
                Output::Video {
                    path: output,
                    frame_rate: FrameRate::new(30, 1)?,
                    codec: VideoCodec::Auto,
                },
                effects,
            ),
            Command::Sequence {
                pattern,
                fps,
                start_number,
                cache_stem,
                output,
                effects,
            } => {
                let frame_rate = parse_frame_rate(&fps)?;
                (
                    Input::sequence(pattern, frame_rate, start_number),
                    frame_rate,
                    start_number,
                    cache_stem,
                    Output::Sequence {
                        pattern: output,
                        format: SequenceFormat::Png,
                        frame_rate,
                        start_number,
                    },
                    effects,
                )
            }
        };

    let effects = parse_effects(effect_args)?;
    let cache = CachePaths::from_stem(cache_stem);
    let cache_hit = cache.exists();
    let mut frames = FrameSequence::open_auto(input, Some(cache))?;
    let mut executor = effects
        .map(|effects| {
            WgpuBackend::new()
                .map(|backend| (Executor::new(backend), effects))
                .map_err(|error| {
                    Error::InvalidArgument(format!("failed to initialize GPU: {error}"))
                })
        })
        .transpose()?;
    let mut writer = None;
    let mut frame_count = 0_u64;

    while let Some(mut frame) = frames.next_frame()? {
        if frame_count == 0 {
            println!(
                "{} cache: {}x{}, {:?}, output fps {}/{} start {}",
                if cache_hit { "read" } else { "streaming into" },
                frame.width,
                frame.height,
                frame.pixel_format,
                output_frame_rate.numerator(),
                output_frame_rate.denominator(),
                output_start_number,
            );
        }

        if let Some((gpu, effects)) = executor.as_mut() {
            process_frame(&mut frame, gpu, effects)?;
        }
        if writer.is_none() {
            writer = Some(motionforge::FrameWriter::open(output.clone())?);
        }
        writer
            .as_mut()
            .expect("writer initialized before writing")
            .write_frame(&frame)?;
        frame_count += 1;
    }

    if let Some(writer) = writer {
        writer.finish()?;
    }

    println!("processed {frame_count} frames");
    Ok(())
}

fn process_frame(
    frame: &mut Frame,
    executor: &mut Executor<WgpuBackend>,
    effects: &mut EffectChain,
) -> Result<()> {
    let descriptor = frame.descriptor();
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(descriptor.image)
        .map_err(|error| Error::InvalidArgument(format!("invalid input texture: {error}")))?;
    graph
        .add_upload(input, frame.pixels.clone())
        .map_err(|error| Error::InvalidArgument(format!("invalid frame upload: {error}")))?;
    let output = effects
        .build(&mut graph, input)
        .map_err(|error| Error::InvalidArgument(format!("failed to build effects: {error}")))?;
    let plan = graph
        .finish()
        .map_err(|error| Error::InvalidArgument(format!("invalid render plan: {error}")))?;
    executor
        .execute(&descriptor, &plan)
        .map_err(|error| Error::InvalidArgument(format!("GPU execution failed: {error}")))?;
    frame.pixels = executor
        .backend_mut()
        .readback_rgba8(output, frame.width, frame.height)
        .map_err(|error| Error::InvalidArgument(format!("GPU readback failed: {error}")))?;
    Ok(())
}

fn parse_effects(args: EffectArgs) -> Result<Option<EffectChain>> {
    let mut chain = EffectChain::new();
    if args.sobel {
        chain.push(SobelEffect);
    }
    if let Some(values) = args.blur {
        let [radius, sigma] = values.as_slice() else {
            return Err(Error::InvalidArgument(
                "blur requires radius and sigma".into(),
            ));
        };
        let radius = radius
            .parse()
            .map_err(|_| Error::InvalidArgument("blur radius must be a u32".into()))?;
        let sigma = sigma
            .parse()
            .map_err(|_| Error::InvalidArgument("blur sigma must be a number".into()))?;
        chain.push(GaussianBlurEffect::new(
            GaussianBlur::new(radius, sigma)
                .map_err(|error| Error::InvalidArgument(error.to_string()))?,
        ));
    }
    Ok((!chain.is_empty()).then_some(chain))
}

fn parse_frame_rate(value: &str) -> Result<FrameRate> {
    let (numerator, denominator) = value.split_once('/').ok_or_else(|| {
        Error::InvalidArgument("fps must be a fraction such as 24/1 or 24000/1001".into())
    })?;
    let numerator = numerator
        .parse()
        .map_err(|_| Error::InvalidArgument("fps numerator must be a u32".into()))?;
    let denominator = denominator
        .parse()
        .map_err(|_| Error::InvalidArgument("fps denominator must be a u32".into()))?;
    FrameRate::new(numerator, denominator)
}
