use ffmpeg_next::{
    Dictionary, Rational, codec, format, frame, media,
    software::scaling::{context::Context as ScalingContext, flag::Flags},
    util::error::EAGAIN,
};
use half::f16;

use crate::{Frame, FrameRate, FrameStream, Input, PixelFormat, Result, error::decode_error};

/// A sequential decoder that normalizes media inputs into a requested packed pixel format.
pub struct FrameDecoder {
    input: format::context::Input,
    decoder: codec::decoder::Video,
    stream_index: usize,
    time_base: Rational,
    scaler: ScalingContext,
    decoded: frame::Video,
    rgba: frame::Video,
    pixel_format: PixelFormat,
    next_index: u64,
    sent_eof: bool,
}

impl FrameDecoder {
    /// Opens a MotionForge input for sequential decoding.
    pub fn open(source: Input) -> Result<Self> {
        Self::open_with_format(source, PixelFormat::Rgba8)
    }

    /// Opens a MotionForge input and selects a packed format from the decoded source format.
    pub fn open_auto(source: Input) -> Result<Self> {
        Self::open_with_requested_format(source, None)
    }

    /// Opens a MotionForge input and converts frames to `pixel_format`.
    pub fn open_with_format(source: Input, pixel_format: PixelFormat) -> Result<Self> {
        Self::open_with_requested_format(source, Some(pixel_format))
    }

    fn open_with_requested_format(
        source: Input,
        requested_pixel_format: Option<PixelFormat>,
    ) -> Result<Self> {
        ffmpeg_next::init().map_err(decode_error)?;

        let input = match source {
            Input::Video { path } => format::input(&path).map_err(decode_error)?,
            Input::Sequence {
                pattern,
                frame_rate,
                start_number,
            } => open_sequence(pattern, frame_rate, start_number)?,
        };

        let stream = input
            .streams()
            .best(media::Type::Video)
            .ok_or_else(|| decode_error(ffmpeg_next::Error::StreamNotFound))?;
        let stream_index = stream.index();
        let time_base = stream.time_base();
        let decoder = codec::context::Context::from_parameters(stream.parameters())
            .map_err(decode_error)?
            .decoder()
            .video()
            .map_err(decode_error)?;
        let pixel_format =
            requested_pixel_format.unwrap_or_else(|| choose_auto_format(decoder.format()));
        let scaler = ScalingContext::get(
            decoder.format(),
            decoder.width(),
            decoder.height(),
            ffmpeg_pixel_format(pixel_format),
            decoder.width(),
            decoder.height(),
            Flags::BILINEAR,
        )
        .map_err(decode_error)?;

        Ok(Self {
            input,
            decoder,
            stream_index,
            time_base,
            scaler,
            decoded: frame::Video::empty(),
            rgba: frame::Video::empty(),
            pixel_format,
            next_index: 0,
            sent_eof: false,
        })
    }
}

fn choose_auto_format(source_format: ffmpeg_next::format::Pixel) -> PixelFormat {
    let name = source_format
        .descriptor()
        .map(|descriptor| descriptor.name())
        .unwrap_or_default();
    let high_precision = [
        "9", "10", "12", "14", "16", "f16", "f32", "float", "48", "64",
    ]
    .iter()
    .any(|marker| name.contains(marker));

    if high_precision {
        PixelFormat::Rgba16Float
    } else {
        PixelFormat::Rgba8
    }
}

impl FrameStream for FrameDecoder {
    fn next_frame(&mut self) -> Result<Option<Frame>> {
        let FrameDecoder {
            input,
            decoder,
            stream_index,
            time_base,
            scaler,
            decoded,
            rgba,
            pixel_format,
            next_index,
            sent_eof,
        } = self;

        loop {
            match decoder.receive_frame(decoded) {
                Ok(()) => {
                    return make_frame(
                        scaler,
                        decoded,
                        rgba,
                        *time_base,
                        *pixel_format,
                        next_index,
                    )
                    .map(Some);
                }
                Err(ffmpeg_next::Error::Eof) => return Ok(None),
                Err(ffmpeg_next::Error::Other { errno }) if errno == EAGAIN => {
                    if *sent_eof {
                        continue;
                    }

                    let packet = input.packets().find_map(|(stream, packet)| {
                        (stream.index() == *stream_index).then_some(packet)
                    });
                    if let Some(packet) = packet {
                        decoder.send_packet(&packet).map_err(decode_error)?;
                    } else {
                        decoder.send_eof().map_err(decode_error)?;
                        *sent_eof = true;
                    }
                }
                Err(error) => return Err(decode_error(error)),
            }
        }
    }
}

fn open_sequence(
    pattern: std::path::PathBuf,
    frame_rate: FrameRate,
    start_number: u32,
) -> Result<format::context::Input> {
    let mut options = Dictionary::new();
    let frame_rate = Rational::new(
        frame_rate.numerator() as i32,
        frame_rate.denominator() as i32,
    );
    options.set("framerate", &frame_rate.to_string());
    options.set("start_number", &start_number.to_string());
    format::input_with_dictionary(&pattern, options).map_err(decode_error)
}

fn make_frame(
    scaler: &mut ScalingContext,
    decoded: &frame::Video,
    rgba: &mut frame::Video,
    time_base: Rational,
    pixel_format: PixelFormat,
    next_index: &mut u64,
) -> Result<Frame> {
    scaler.run(decoded, rgba).map_err(decode_error)?;

    let width = rgba.width();
    let height = rgba.height();
    let scaler_bytes_per_pixel = scaler_bytes_per_pixel(pixel_format);
    let row_bytes = width as usize * scaler_bytes_per_pixel;
    let stride = rgba.stride(0);
    let source = rgba.data(0);
    let mut scaler_pixels = Vec::with_capacity(row_bytes * height as usize);

    for row in source.chunks(stride).take(height as usize) {
        scaler_pixels.extend_from_slice(&row[..row_bytes]);
    }

    let frame = Frame {
        index: *next_index,
        pts_seconds: decoded.timestamp().unwrap_or(0) as f64 * f64::from(time_base),
        width,
        height,
        pixel_format,
        pixels: convert_pixels(scaler_pixels, pixel_format),
    };
    *next_index += 1;
    Ok(frame)
}

fn ffmpeg_pixel_format(pixel_format: PixelFormat) -> ffmpeg_next::format::Pixel {
    match pixel_format {
        PixelFormat::Rgba8 => ffmpeg_next::format::Pixel::RGBA,
        PixelFormat::Rgba16 => ffmpeg_next::format::Pixel::RGBA64LE,
        PixelFormat::Rgba16Float | PixelFormat::Rgba32Float => ffmpeg_next::format::Pixel::RGBA64LE,
    }
}

fn scaler_bytes_per_pixel(pixel_format: PixelFormat) -> usize {
    match pixel_format {
        PixelFormat::Rgba8 => 4,
        PixelFormat::Rgba16 | PixelFormat::Rgba16Float | PixelFormat::Rgba32Float => 8,
    }
}

fn convert_pixels(pixels: Vec<u8>, pixel_format: PixelFormat) -> Vec<u8> {
    match pixel_format {
        PixelFormat::Rgba8 | PixelFormat::Rgba16 => pixels,
        PixelFormat::Rgba16Float => pixels
            .chunks_exact(2)
            .flat_map(|component| {
                let normalized =
                    u16::from_le_bytes([component[0], component[1]]) as f32 / u16::MAX as f32;
                f16::from_f32(normalized).to_le_bytes()
            })
            .collect(),
        PixelFormat::Rgba32Float => pixels
            .chunks_exact(2)
            .flat_map(|component| {
                let normalized =
                    u16::from_le_bytes([component[0], component[1]]) as f32 / u16::MAX as f32;
                normalized.to_le_bytes()
            })
            .collect(),
    }
}
