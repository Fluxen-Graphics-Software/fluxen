//! Command line front end for MotionForge.

use motionforge_io::{CachePaths, Error, FrameRate, FrameSequence, FrameStream, Input, Result};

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
            return Err(Error::InvalidArgument(
                "usage: motionforge video <path> <cache-stem> | motionforge sequence <pattern> <fps> <start-number> <cache-stem>".into(),
            ));
        }
    };

    let cache = CachePaths::from_stem(required_argument(&mut args, "cache stem")?);
    let cache_hit = cache.exists();
    let mut frames = FrameSequence::open_auto(input, Some(cache))?;
    let mut frame_count = 0_u64;

    while let Some(frame) = frames.next_frame()? {
        if frame_count == 0 {
            println!(
                "{} cache: {}x{}, {:?}",
                if cache_hit { "read" } else { "streaming into" },
                frame.width,
                frame.height,
                frame.pixel_format,
            );
        }

        // Upload `frame.pixels` here with wgpu::Queue::write_texture.
        // The same frame is written to the cache before this loop receives it.
        frame_count += 1;
    }

    println!("processed {frame_count} frames");
    Ok(())
}

fn required_argument(args: &mut impl Iterator<Item = String>, name: &str) -> Result<String> {
    args.next()
        .ok_or_else(|| Error::InvalidArgument(format!("missing {name}")))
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
