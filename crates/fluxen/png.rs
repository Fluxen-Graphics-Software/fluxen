//! Caller-owned PNG streams. The host owns path policy, cancellation and publication.

use crate::{
    algorithms::{StatisticsError, raw_rgba8_pixels},
    frame::{BufferError, ImageBuffer},
    prelude::{AlphaMode, ColorMetadata, ColorSpace},
};
use image::{ImageFormat, ImageReader, Limits};
use std::{
    fmt,
    io::{BufRead, Seek, Write},
};

/// Inclusive PNG raster limits and the decoder's allocation budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeLimits {
    /// Maximum width in pixels.
    pub max_width: u32,
    /// Maximum height in pixels.
    pub max_height: u32,
    /// Decoder allocation limit in bytes. This is not a process-wide memory cap.
    pub max_alloc: u64,
}

/// Errors from the bounded still-image path.
#[derive(Debug)]
pub enum PngError {
    /// The packed output layout is invalid before encoding starts.
    InvalidLayout(StatisticsError),
    /// The PNG decoder rejected the stream or its limits.
    Decode(image::ImageError),
    /// The decoded buffer was not a valid packed image.
    InvalidBuffer(BufferError),
    /// The encoder or output stream failed. Discard the incomplete output.
    Encode(::png::EncodingError),
}

impl fmt::Display for PngError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLayout(error) => write!(f, "Invalid PNG layout: {error}"),
            Self::Decode(error) => write!(f, "Could not decode PNG: {error}"),
            Self::InvalidBuffer(error) => write!(f, "Invalid decoded PNG: {error}"),
            Self::Encode(error) => write!(f, "Could not encode PNG: {error}"),
        }
    }
}

impl std::error::Error for PngError {}

/// Decode one PNG into packed, straight RGBA8 in top-to-bottom row order.
///
/// The caller selects the sRGB interpretation. This operation does not
/// convert embedded profiles. The image decoder expands missing alpha
/// to opaque and converts supported PNG samples to eight-bit channels.
///
/// # Errors
///
/// Reject malformed or unsupported input, exceeded decoder limits and
/// invalid packed output. The caller bounds the encoded stream separately.
pub fn decode_rgba8(
    reader: impl BufRead + Seek,
    bounds: DecodeLimits,
) -> Result<ImageBuffer, PngError> {
    let mut limits = Limits::default();
    limits.max_image_width = Some(bounds.max_width);
    limits.max_image_height = Some(bounds.max_height);
    limits.max_alloc = Some(bounds.max_alloc);
    let mut decoder = ImageReader::with_format(reader, ImageFormat::Png);
    decoder.limits(limits);
    let image = decoder.decode().map_err(PngError::Decode)?.into_rgba8();
    ImageBuffer::rgba8(
        image.width(),
        image.height(),
        image.into_raw(),
        ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
    )
    .map_err(PngError::InvalidBuffer)
}

/// Encode straight sRGB RGBA8 unchanged, with a perceptual sRGB chunk.
///
/// Pass one tightly packed raster in top-to-bottom row order. The caller
/// supplies the stream and owns flushing, synchronization and publication.
///
/// # Errors
///
/// Reject invalid dimensions or lengths before writing. On failure after
/// encoding begins the caller must discard the partial stream.
pub fn encode_rgba8(
    writer: impl Write,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<(), PngError> {
    raw_rgba8_pixels(rgba, width, height).map_err(PngError::InvalidLayout)?;
    let mut encoder = ::png::Encoder::new(writer, width, height);
    encoder.set_color(::png::ColorType::Rgba);
    encoder.set_depth(::png::BitDepth::Eight);
    encoder.set_source_srgb(::png::SrgbRenderingIntent::Perceptual);
    let mut output = encoder.write_header().map_err(PngError::Encode)?;
    output.write_image_data(rgba).map_err(PngError::Encode)?;
    output.finish().map_err(PngError::Encode)
}
