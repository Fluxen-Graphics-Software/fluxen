//! Command line front end for MotionForge.

use std::collections::VecDeque;

mod args;

use args::{Cli, Command, EffectArgs};
use clap::Parser;
use motionforge::CachePaths;
use motionforge::advanced::EffectChain;
use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, Error, Executor, FrameDesc, FrameRate, FrameRateSpec,
    FrameSequence, FrameSink, FrameStream, GaussianBlur, GaussianBlurEffect, Input, IoPixelFormat,
    Output, ReadbackTicket, RenderGraph, Result, SequenceFormat, SobelEffect, VideoCodec,
    WgpuBackend, WgpuSubmission,
};

fn main() -> Result<()> {
    let command = match Cli::parse().command {
        Command::Exr {
            input,
            layer,
            channels,
            output,
            effects,
        } => return run_exr(input, layer, channels, output, effects),
        command => command,
    };
    let (input, output_frame_rate, output_start_number, cache_stem, mut output, effect_args) =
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
                let output_frame_rate = match frame_rate {
                    FrameRateSpec::Constant(rate) => rate,
                    FrameRateSpec::Auto => FrameRate::new(25, 1)?,
                };
                (
                    Input::sequence(pattern, frame_rate, start_number),
                    output_frame_rate,
                    start_number,
                    cache_stem,
                    Output::Sequence {
                        pattern: output,
                        format: SequenceFormat::Png,
                        frame_rate: output_frame_rate,
                        start_number,
                    },
                    effects,
                )
            }
            Command::Exr { .. } => unreachable!("EXR command is handled before packed processing"),
        };

    let effects = parse_effects(effect_args)?;
    let cache = CachePaths::from_stem(cache_stem);
    let cache_hit = cache.exists();
    let mut frames = FrameSequence::open_with_format(input, IoPixelFormat::Rgba8, Some(cache))?;
    let output_frame_rate = frames.frame_rate().unwrap_or(output_frame_rate);
    match &mut output {
        Output::Video { frame_rate, .. } | Output::Sequence { frame_rate, .. } => {
            *frame_rate = output_frame_rate;
        }
        Output::VideoVfr { .. } => {}
    }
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
    let mut pending = VecDeque::new();

    while let Some(frame) = frames.next_envelope()? {
        let packed = frame.packed()?;
        if frame_count == 0 {
            println!(
                "{} cache: {}x{}, {:?}, output fps {}/{} start {}",
                if cache_hit { "read" } else { "streaming into" },
                packed.width,
                packed.height,
                packed.pixel_format,
                output_frame_rate.numerator(),
                output_frame_rate.denominator(),
                output_start_number,
            );
        }

        if let Some((gpu, effects)) = executor.as_mut() {
            let (submission, readback) = submit_frame(&frame, gpu, effects)?;
            pending.push_back(PendingFrame {
                frame,
                submission,
                readback,
            });
            if pending.len() >= 3 {
                write_completed(
                    pending.pop_front().expect("pending frame exists"),
                    gpu,
                    &mut writer,
                    &output,
                )?;
            }
        } else {
            write_envelope(&frame, &mut writer, &output)?;
        }
        frame_count += 1;
    }

    if let Some((gpu, _)) = executor.as_mut() {
        while let Some(frame) = pending.pop_front() {
            write_completed(frame, gpu, &mut writer, &output)?;
        }
    }

    if let Some(writer) = writer {
        writer.finish()?;
    }

    println!("processed {frame_count} frames");
    Ok(())
}

fn run_exr(
    input: std::path::PathBuf,
    layer: String,
    channels: String,
    output: std::path::PathBuf,
    effect_args: EffectArgs,
) -> Result<()> {
    let mut document = motionforge::ImageDocument::read(&input)?;
    let channel_names = channels
        .split(',')
        .filter(|channel| !channel.is_empty())
        .collect::<Vec<_>>();
    if channel_names.is_empty() {
        return Err(Error::InvalidArgument(
            "EXR channels must contain at least one name".into(),
        ));
    }
    let selection = motionforge::PlaneSelection::new(layer, channel_names);
    let plane = document.select_plane(selection.clone())?;
    if effect_args.sobel {
        return Err(Error::InvalidArgument(
            "Sobel currently requires an RGBA8 input and is not available for EXR float planes"
                .into(),
        ));
    }
    let mut effects = parse_effects(effect_args)?;
    let Some(effects) = effects.as_mut() else {
        println!(
            "validated EXR plane {}x{} as {:?}",
            document.width,
            document.height,
            plane.texture_desc().format
        );
        return document.write(output);
    };
    let mut graph = RenderGraph::new();
    let descriptor = plane.texture_desc();
    let input_texture = graph
        .import_texture(descriptor)
        .map_err(|error| Error::InvalidArgument(format!("invalid EXR plane: {error}")))?;
    graph
        .add_upload(input_texture, plane.rgba32_float_bytes())
        .map_err(|error| Error::InvalidArgument(format!("invalid EXR upload: {error}")))?;
    let output_texture = effects
        .build(&mut graph, input_texture)
        .map_err(|error| Error::InvalidArgument(format!("failed to build EXR effects: {error}")))?;
    let plan = graph
        .finish()
        .map_err(|error| Error::InvalidArgument(format!("invalid EXR render plan: {error}")))?;
    let mut executor =
        Executor::new(WgpuBackend::new().map_err(|error| {
            Error::InvalidArgument(format!("failed to initialize GPU: {error}"))
        })?);
    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: motionforge::Timestamp(0.0),
        index: 0,
    };
    executor
        .execute(&frame, &plan)
        .map_err(|error| Error::InvalidArgument(format!("EXR GPU execution failed: {error}")))?;
    let bytes = executor
        .backend_mut()
        .readback_rgba32_float(output_texture, document.width, document.height)
        .map_err(|error| Error::InvalidArgument(format!("EXR GPU readback failed: {error}")))?;
    let processed = motionforge::ImagePlane::from_rgba32_float_bytes(
        document.width,
        document.height,
        selection.channels.clone(),
        &bytes,
    )?;
    document.replace_plane(&selection, &processed)?;
    println!(
        "processed EXR plane {}x{} as {:?}",
        document.width,
        document.height,
        plane.texture_desc().format
    );
    document.write(output)
}

struct PendingFrame {
    frame: motionforge::FrameEnvelope,
    submission: WgpuSubmission,
    readback: ReadbackTicket,
}

fn submit_frame(
    frame: &motionforge::FrameEnvelope,
    executor: &mut Executor<WgpuBackend>,
    effects: &mut EffectChain,
) -> Result<(WgpuSubmission, ReadbackTicket)> {
    let descriptor = frame.descriptor()?;
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(descriptor.image)
        .map_err(|error| Error::InvalidArgument(format!("invalid input texture: {error}")))?;
    graph
        .add_upload(input, frame.packed()?.pixels.clone())
        .map_err(|error| Error::InvalidArgument(format!("invalid frame upload: {error}")))?;
    let output = effects
        .build(&mut graph, input)
        .map_err(|error| Error::InvalidArgument(format!("failed to build effects: {error}")))?;
    let plan = graph
        .finish()
        .map_err(|error| Error::InvalidArgument(format!("invalid render plan: {error}")))?;
    let submission = executor
        .execute(&descriptor, &plan)
        .map_err(|error| Error::InvalidArgument(format!("GPU execution failed: {error}")))?;
    let readback = executor
        .backend_mut()
        .begin_readback_for_submission(
            &submission,
            output,
            frame.packed()?.width,
            frame.packed()?.height,
        )
        .map_err(|error| Error::InvalidArgument(format!("GPU readback failed: {error}")))?;
    Ok((submission, readback))
}

fn write_completed(
    mut pending: PendingFrame,
    executor: &mut Executor<WgpuBackend>,
    writer: &mut Option<motionforge::FrameWriter>,
    output: &Output,
) -> Result<()> {
    loop {
        if let Some(pixels) = executor
            .backend_mut()
            .poll_readback(&mut pending.readback)
            .map_err(|error| Error::InvalidArgument(format!("GPU readback failed: {error}")))?
        {
            let packed = pending.frame.packed()?.clone();
            pending.frame = motionforge::FrameEnvelope::new(
                pending.frame.index,
                pending.frame.pts_seconds,
                motionforge::FramePayload::Packed(motionforge::PackedImage { pixels, ..packed }),
            )?;
            break;
        }
        std::thread::yield_now();
    }
    while executor
        .poll_submission(&mut pending.submission)
        .map_err(|error| Error::InvalidArgument(format!("GPU submission failed: {error}")))?
        == motionforge::SubmissionStatus::Pending
    {
        std::thread::yield_now();
    }
    write_envelope(&pending.frame, writer, output)
}

fn write_envelope(
    frame: &motionforge::FrameEnvelope,
    writer: &mut Option<motionforge::FrameWriter>,
    output: &Output,
) -> Result<()> {
    if writer.is_none() {
        *writer = Some(motionforge::FrameWriter::open(output.clone())?);
    }
    writer
        .as_mut()
        .expect("writer initialized before writing")
        .write_envelope(frame)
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

fn parse_frame_rate(value: &str) -> Result<FrameRateSpec> {
    if value.eq_ignore_ascii_case("auto") {
        return Ok(FrameRateSpec::Auto);
    }
    let (numerator, denominator) = value.split_once('/').ok_or_else(|| {
        Error::InvalidArgument("fps must be auto or a fraction such as 24/1 or 24000/1001".into())
    })?;
    let numerator = numerator
        .parse()
        .map_err(|_| Error::InvalidArgument("fps numerator must be a u32".into()))?;
    let denominator = denominator
        .parse()
        .map_err(|_| Error::InvalidArgument("fps denominator must be a u32".into()))?;
    FrameRate::new(numerator, denominator).map(FrameRateSpec::Constant)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_auto_frame_rate() {
        assert_eq!(parse_frame_rate("auto").unwrap(), FrameRateSpec::Auto);
        assert_eq!(parse_frame_rate("AUTO").unwrap(), FrameRateSpec::Auto);
    }
}
