use ffmpeg_next::{
    Dictionary, Rational, codec, format, frame, media,
    software::scaling::{context::Context as ScalingContext, flag::Flags},
    util::error::EAGAIN,
};
use motionforge_core::{AlphaMode, ColorMetadata, ColorSpace};

use crate::{
    FrameEnvelope, FramePayload, FrameRate, FrameRateSpec, FrameStream, Input, PackedImage,
    PixelFormat, Result, error::decode_error,
};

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
    color: ColorMetadata,
    frame_rate: Option<FrameRate>,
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

        let sequence_frame_rate = match &source {
            Input::Sequence { frame_rate, .. } => match frame_rate {
                FrameRateSpec::Constant(frame_rate) => Some(*frame_rate),
                FrameRateSpec::Auto => None,
            },
            Input::Video { .. } => None,
        };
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
        let frame_rate = sequence_frame_rate.or_else(|| stream_frame_rate(&stream));
        let decoder = codec::context::Context::from_parameters(stream.parameters())
            .map_err(decode_error)?
            .decoder()
            .video()
            .map_err(decode_error)?;
        let pixel_format =
            requested_pixel_format.unwrap_or_else(|| choose_auto_format(decoder.format()));
        let color = ColorMetadata {
            color_space: match decoder.color_space() {
                ffmpeg_next::util::color::Space::BT2020NCL
                | ffmpeg_next::util::color::Space::BT2020CL => ColorSpace::Rec2020,
                ffmpeg_next::util::color::Space::BT709 => ColorSpace::Rec709,
                _ => ColorSpace::Srgb,
            },
            alpha_mode: AlphaMode::Straight,
        };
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
            color,
            frame_rate,
            next_index: 0,
            sent_eof: false,
        })
    }
}

fn stream_frame_rate(stream: &format::stream::Stream<'_>) -> Option<FrameRate> {
    [stream.avg_frame_rate(), stream.rate()]
        .into_iter()
        .find_map(|rate| FrameRate::new(rate.numerator() as u32, rate.denominator() as u32).ok())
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
    fn next_envelope(&mut self) -> Result<Option<FrameEnvelope>> {
        let FrameDecoder {
            input,
            decoder,
            stream_index,
            time_base,
            scaler,
            decoded,
            rgba,
            pixel_format,
            color,
            frame_rate: _,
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
                        *color,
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

    fn frame_rate(&self) -> Option<FrameRate> {
        self.frame_rate
    }
}

fn open_sequence(
    pattern: std::path::PathBuf,
    frame_rate: FrameRateSpec,
    start_number: u32,
) -> Result<format::context::Input> {
    let mut options = Dictionary::new();
    if let FrameRateSpec::Constant(frame_rate) = frame_rate {
        let frame_rate = Rational::new(
            frame_rate.numerator() as i32,
            frame_rate.denominator() as i32,
        );
        options.set("framerate", &frame_rate.to_string());
    }
    options.set("start_number", &start_number.to_string());
    format::input_with_dictionary(&pattern, options).map_err(decode_error)
}

fn make_frame(
    scaler: &mut ScalingContext,
    decoded: &frame::Video,
    rgba: &mut frame::Video,
    time_base: Rational,
    pixel_format: PixelFormat,
    color: ColorMetadata,
    next_index: &mut u64,
) -> Result<FrameEnvelope> {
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

    let index = *next_index;
    let pts_seconds = decoded.timestamp().unwrap_or(0) as f64 * f64::from(time_base);
    let packed = PackedImage {
        width,
        height,
        pixel_format,
        color,
        pixels: convert_pixels(scaler_pixels, pixel_format),
    };
    *next_index += 1;
    FrameEnvelope::new(index, pts_seconds, FramePayload::Packed(packed))
}

fn ffmpeg_pixel_format(pixel_format: PixelFormat) -> ffmpeg_next::format::Pixel {
    match pixel_format {
        PixelFormat::Rgba8 => ffmpeg_next::format::Pixel::RGBA,
        PixelFormat::Rgba16 => ffmpeg_next::format::Pixel::RGBA64LE,
        PixelFormat::Rgba16Float => ffmpeg_next::format::Pixel::RGBAF16LE,
        PixelFormat::Rgba32Float => ffmpeg_next::format::Pixel::RGBAF32LE,
    }
}

fn scaler_bytes_per_pixel(pixel_format: PixelFormat) -> usize {
    match pixel_format {
        PixelFormat::Rgba8 => 4,
        PixelFormat::Rgba16 | PixelFormat::Rgba16Float => 8,
        PixelFormat::Rgba32Float => 16,
    }
}

fn convert_pixels(pixels: Vec<u8>, pixel_format: PixelFormat) -> Vec<u8> {
    match pixel_format {
        PixelFormat::Rgba8 | PixelFormat::Rgba16 | PixelFormat::Rgba16Float => pixels,
        PixelFormat::Rgba32Float => pixels,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_native_float_sample_bytes() {
        let half_pixels = [0x00, 0x3c, 0x00, 0x3c];
        assert_eq!(
            convert_pixels(half_pixels.to_vec(), PixelFormat::Rgba16Float),
            half_pixels
        );

        let float_pixels = 1.5f32.to_le_bytes().repeat(4);
        assert_eq!(
            convert_pixels(float_pixels.clone(), PixelFormat::Rgba32Float),
            float_pixels
        );
    }

    #[test]
    fn selects_matching_ffmpeg_storage_formats() {
        assert_eq!(
            ffmpeg_pixel_format(PixelFormat::Rgba16Float),
            ffmpeg_next::format::Pixel::RGBAF16LE
        );
        assert_eq!(
            ffmpeg_pixel_format(PixelFormat::Rgba32Float),
            ffmpeg_next::format::Pixel::RGBAF32LE
        );
        assert_eq!(scaler_bytes_per_pixel(PixelFormat::Rgba32Float), 16);
    }
}
