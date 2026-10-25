//! Command line front end for MotionForge.

use motionforge_algorithms::GaussianBlur;
use motionforge_fx::{EffectChain, GaussianBlurEffect, SobelEffect};
use motionforge_gpu::{Executor, RenderGraph};
use motionforge_io::{
    CachePaths, Error, Frame, FrameRate, FrameSequence, FrameStream, Input, Result,
};
use motionforge_wgpu::WgpuBackend;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let input_kind = required_argument(&mut args, "input kind (`video` or `sequence`)")?;

    let input = match input_kind.as_str() {
        "video" => Input::video(required_argument(&mut args, "video path")?),
        "sequence" => Input::sequence(
            required_argument(&mut args, "sequence pattern")?,
            parse_frame_rate(&required_argument(&mut args, "sequence fps")?)?,
            required_argument(&mut args, "sequence start number")?
                .parse()
                .map_err(|_| {
                    Error::InvalidArgument("sequence start number must be a u32".into())
                })?,
        ),
        _ => {
            return Err(Error::InvalidArgument(usage().into()));
        }
    };

    let cache = CachePaths::from_stem(required_argument(&mut args, "cache stem")?);
    let effects = parse_effects(&mut args)?;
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
    let mut frame_count = 0_u64;

    while let Some(mut frame) = frames.next_frame()? {
        if frame_count == 0 {
            println!(
                "{} cache: {}x{}, {:?}",
                if cache_hit { "read" } else { "streaming into" },
                frame.width,
                frame.height,
                frame.pixel_format,
            );
        }

        if let Some((gpu, effects)) = executor.as_mut() {
            process_frame(&mut frame, gpu, effects)?;
        }
        frame_count += 1;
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

fn parse_effects(args: &mut impl Iterator<Item = String>) -> Result<Option<EffectChain>> {
    let mut chain = EffectChain::new();
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--sobel" => {
                chain.push(SobelEffect);
            }
            "--blur" => {
                let radius = required_argument(args, "blur radius")?
                    .parse()
                    .map_err(|_| Error::InvalidArgument("blur radius must be a u32".into()))?;
                let sigma = required_argument(args, "blur sigma")?
                    .parse()
                    .map_err(|_| Error::InvalidArgument("blur sigma must be a number".into()))?;
                chain.push(GaussianBlurEffect::new(
                    GaussianBlur::new(radius, sigma)
                        .map_err(|error| Error::InvalidArgument(error.to_string()))?,
                ));
            }
            unknown => {
                return Err(Error::InvalidArgument(format!(
                    "unknown option {unknown}; {}",
                    usage()
                )));
            }
        }
    }
    Ok((!chain.is_empty()).then_some(chain))
}

fn required_argument(args: &mut impl Iterator<Item = String>, name: &str) -> Result<String> {
    args.next()
        .ok_or_else(|| Error::InvalidArgument(format!("missing {name}; {}", usage())))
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

fn usage() -> &'static str {
    "usage: motionforge video <path> <cache-stem> [--sobel] [--blur <radius> <sigma>] | motionforge sequence <pattern> <fps> <start-number> <cache-stem> [--sobel] [--blur <radius> <sigma>]"
}
