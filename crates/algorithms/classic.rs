//! Deterministic RGBA8 references for classic image-processing operations.
//!
//! The functions in this module are backend-neutral correctness references. They use tightly
//! packed, row-major RGBA8 pixels and preserve the input alpha channel unless an operation
//! resamples the image. Bilinear resampling interpolates premultiplied color to avoid transparent
//! color fringes and returns straight-alpha RGBA8 pixels.

use fluxen_core::BorderPolicy;

/// An owned, tightly packed RGBA8 result whose extent may differ from its input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rgba8Image {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Row-major RGBA8 pixels.
    pub pixels: Vec<u8>,
}

/// A rectangular crop in integer pixel coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CropRect {
    /// Horizontal offset from the input's left edge.
    pub x: u32,
    /// Vertical offset from the input's top edge.
    pub y: u32,
    /// Crop width in pixels.
    pub width: u32,
    /// Crop height in pixels.
    pub height: u32,
}

impl CropRect {
    /// Creates a crop rectangle without consulting an image extent.
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

/// Filtering policy used when resizing an RGBA8 image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResizeFilter {
    /// Select the source pixel whose center is nearest to the destination sample.
    Nearest,
    /// Interpolate four source pixels in premultiplied-alpha space.
    Bilinear,
}

/// Axis selection for an exact image flip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlipAxis {
    /// Reverse each row.
    Horizontal,
    /// Reverse the row order.
    Vertical,
    /// Reverse both axes, equivalent to a half turn.
    Both,
}

/// Exact rotations in multiples of 90 degrees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuarterTurn {
    /// Rotate 90 degrees clockwise.
    Clockwise90,
    /// Rotate 180 degrees.
    Half,
    /// Rotate 90 degrees counter-clockwise.
    CounterClockwise90,
}

/// Named perceptual palettes for mapping luminance to RGB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PseudocolorPalette {
    /// Google's high-contrast Turbo palette, represented by deterministic anchor colors.
    Turbo,
    /// A perceptually ordered blue-green-yellow palette.
    Viridis,
    /// A perceptually ordered black-purple-orange-yellow palette.
    Inferno,
}

/// Configuration for local-mean adaptive thresholding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveThreshold {
    /// Neighborhood radius; the complete window has size `2 * radius + 1`.
    pub radius: u32,
    /// Value subtracted from the local mean before comparison.
    pub bias: i16,
    /// Sampling behavior outside the image.
    pub border: BorderPolicy,
}

impl AdaptiveThreshold {
    /// Creates a validated adaptive-threshold configuration.
    pub fn new(radius: u32, bias: i16, border: BorderPolicy) -> Result<Self, ClassicError> {
        if radius == 0 || radius > MAX_ADAPTIVE_RADIUS {
            return Err(ClassicError::InvalidAdaptiveRadius { radius });
        }
        validate_border(border)?;
        Ok(Self {
            radius,
            bias,
            border,
        })
    }
}

/// Errors returned by classic RGBA8 reference operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClassicError {
    /// Width and height must both be non-zero.
    InvalidDimensions {
        /// Image width in pixels.
        width: u32,
        /// Image height in pixels.
        height: u32,
    },
    /// Image dimensions overflow host allocation limits.
    ImageTooLarge,
    /// Input bytes do not match the declared RGBA8 extent.
    InputLength {
        /// Required input length in bytes.
        expected: usize,
        /// Actual input length in bytes.
        actual: usize,
    },
    /// The adaptive neighborhood radius is zero or exceeds the reference limit.
    InvalidAdaptiveRadius {
        /// Radius supplied to the operation, in pixels.
        radius: u32,
    },
    /// A constant border component is non-finite or outside the normalized range.
    InvalidBorderConstant,
    /// A crop has a zero extent.
    EmptyCrop {
        /// Crop rectangle supplied to the operation.
        rect: CropRect,
    },
    /// A crop extends beyond its source image.
    CropOutOfBounds {
        /// Source image width in pixels.
        image_width: u32,
        /// Source image height in pixels.
        image_height: u32,
        /// Crop rectangle supplied to the operation.
        rect: CropRect,
    },
}

impl std::fmt::Display for ClassicError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidDimensions { width, height } => write!(
                formatter,
                "image dimensions must be non-zero, received {width}x{height}"
            ),
            Self::ImageTooLarge => {
                formatter.write_str("image dimensions exceed host allocation limits")
            }
            Self::InputLength { expected, actual } => {
                write!(
                    formatter,
                    "expected {expected} RGBA8 bytes, received {actual}"
                )
            }
            Self::InvalidAdaptiveRadius { radius } => write!(
                formatter,
                "adaptive threshold radius must be in 1..={MAX_ADAPTIVE_RADIUS}, received {radius}"
            ),
            Self::InvalidBorderConstant => formatter
                .write_str("constant border components must be finite normalized values in [0, 1]"),
            Self::EmptyCrop { rect } => write!(
                formatter,
                "crop extent must be non-zero, received {}x{}",
                rect.width, rect.height
            ),
            Self::CropOutOfBounds {
                image_width,
                image_height,
                rect,
            } => write!(
                formatter,
                "crop at ({}, {}) with extent {}x{} exceeds image extent {}x{}",
                rect.x, rect.y, rect.width, rect.height, image_width, image_height
            ),
        }
    }
}

impl std::error::Error for ClassicError {}

const MAX_ADAPTIVE_RADIUS: u32 = 255;

/// Converts packed RGBA8 pixels to Rec. 601 luma while preserving alpha.
pub fn grayscale_rgba8(input: &[u8], width: u32, height: u32) -> Result<Vec<u8>, ClassicError> {
    validate_input(input, width, height)?;
    Ok(map_luminance(input, |luma| luma))
}

/// Inverts RGB channels in packed RGBA8 pixels while preserving alpha.
pub fn negative_rgba8(input: &[u8], width: u32, height: u32) -> Result<Vec<u8>, ClassicError> {
    validate_input(input, width, height)?;
    let mut output = Vec::with_capacity(input.len());
    for pixel in input.as_chunks::<4>().0 {
        output.extend_from_slice(&[255 - pixel[0], 255 - pixel[1], 255 - pixel[2], pixel[3]]);
    }
    Ok(output)
}

/// Applies a fixed inclusive threshold to Rec. 601 luma and preserves alpha.
pub fn threshold_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    threshold: u8,
) -> Result<Vec<u8>, ClassicError> {
    validate_input(input, width, height)?;
    Ok(map_luminance(input, |luma| {
        if luma >= threshold { 255 } else { 0 }
    }))
}

/// Applies a local-mean adaptive threshold to Rec. 601 luma and preserves alpha.
pub fn adaptive_threshold_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: AdaptiveThreshold,
) -> Result<Vec<u8>, ClassicError> {
    validate_input(input, width, height)?;
    if config.radius == 0 || config.radius > MAX_ADAPTIVE_RADIUS {
        return Err(ClassicError::InvalidAdaptiveRadius {
            radius: config.radius,
        });
    }
    validate_border(config.border)?;

    let radius = config.radius as i64;
    let diameter = radius * 2 + 1;
    let sample_count = diameter * diameter;
    let mut output = vec![0; input.len()];
    for y in 0..height as i64 {
        for x in 0..width as i64 {
            let mut sum = 0_u64;
            for sample_y in y - radius..=y + radius {
                for sample_x in x - radius..=x + radius {
                    sum +=
                        sample_luma(input, width, height, sample_x, sample_y, config.border) as u64;
                }
            }
            let local_mean = (sum + sample_count as u64 / 2) / sample_count as u64;
            let local_threshold = (local_mean as i64 - i64::from(config.bias)).clamp(0, 255) as u8;
            let source = pixel_offset(width, x as u32, y as u32);
            let value = if luma(&input[source..source + 4]) >= local_threshold {
                255
            } else {
                0
            };
            output[source..source + 3].fill(value);
            output[source + 3] = input[source + 3];
        }
    }
    Ok(output)
}

/// Computes the absolute four-neighbor Laplacian of luma and preserves alpha.
pub fn laplacian_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    border: BorderPolicy,
) -> Result<Vec<u8>, ClassicError> {
    validate_input(input, width, height)?;
    validate_border(border)?;
    let mut output = vec![0; input.len()];
    for y in 0..height as i64 {
        for x in 0..width as i64 {
            let center = i32::from(sample_luma(input, width, height, x, y, border));
            let neighbors = [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]
                .into_iter()
                .map(|(sample_x, sample_y)| {
                    i32::from(sample_luma(
                        input, width, height, sample_x, sample_y, border,
                    ))
                })
                .sum::<i32>();
            let magnitude = (neighbors - 4 * center).unsigned_abs().min(255) as u8;
            let offset = pixel_offset(width, x as u32, y as u32);
            output[offset..offset + 3].fill(magnitude);
            output[offset + 3] = input[offset + 3];
        }
    }
    Ok(output)
}

/// Maps Rec. 601 luma through a named pseudocolor palette while preserving alpha.
pub fn pseudocolor_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    palette: PseudocolorPalette,
) -> Result<Vec<u8>, ClassicError> {
    validate_input(input, width, height)?;
    let anchors = palette_anchors(palette);
    let mut output = Vec::with_capacity(input.len());
    for pixel in input.as_chunks::<4>().0 {
        let color = interpolate_palette(anchors, luma(pixel));
        output.extend_from_slice(&[color[0], color[1], color[2], pixel[3]]);
    }
    Ok(output)
}

/// Extracts an in-bounds integer rectangle from a packed RGBA8 image.
pub fn crop_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    rect: CropRect,
) -> Result<Rgba8Image, ClassicError> {
    validate_input(input, width, height)?;
    if rect.width == 0 || rect.height == 0 {
        return Err(ClassicError::EmptyCrop { rect });
    }
    let right = rect.x.checked_add(rect.width);
    let bottom = rect.y.checked_add(rect.height);
    if right.is_none_or(|right| right > width) || bottom.is_none_or(|bottom| bottom > height) {
        return Err(ClassicError::CropOutOfBounds {
            image_width: width,
            image_height: height,
            rect,
        });
    }

    let output_len = rgba8_len(rect.width, rect.height)?;
    let row_len = rect.width as usize * 4;
    let mut pixels = Vec::with_capacity(output_len);
    for y in rect.y..rect.y + rect.height {
        let start = pixel_offset(width, rect.x, y);
        pixels.extend_from_slice(&input[start..start + row_len]);
    }
    Ok(Rgba8Image {
        width: rect.width,
        height: rect.height,
        pixels,
    })
}

/// Resizes packed RGBA8 pixels with a pixel-center coordinate convention.
pub fn resize_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    output_width: u32,
    output_height: u32,
    filter: ResizeFilter,
) -> Result<Rgba8Image, ClassicError> {
    validate_input(input, width, height)?;
    let output_len = validate_extent(output_width, output_height)?;
    let mut pixels = vec![0; output_len];
    for output_y in 0..output_height {
        let source_y = source_coordinate(output_y, height, output_height);
        for output_x in 0..output_width {
            let source_x = source_coordinate(output_x, width, output_width);
            let pixel = match filter {
                ResizeFilter::Nearest => nearest_sample(input, width, height, source_x, source_y),
                ResizeFilter::Bilinear => {
                    bilinear_premultiplied_sample(input, width, height, source_x, source_y)
                }
            };
            let destination = pixel_offset(output_width, output_x, output_y);
            pixels[destination..destination + 4].copy_from_slice(&pixel);
        }
    }
    Ok(Rgba8Image {
        width: output_width,
        height: output_height,
        pixels,
    })
}

/// Flips packed RGBA8 pixels exactly along one or both axes.
pub fn flip_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    axis: FlipAxis,
) -> Result<Rgba8Image, ClassicError> {
    validate_input(input, width, height)?;
    let mut pixels = vec![0; input.len()];
    for y in 0..height {
        for x in 0..width {
            let source_x = if matches!(axis, FlipAxis::Horizontal | FlipAxis::Both) {
                width - 1 - x
            } else {
                x
            };
            let source_y = if matches!(axis, FlipAxis::Vertical | FlipAxis::Both) {
                height - 1 - y
            } else {
                y
            };
            copy_pixel(input, width, source_x, source_y, &mut pixels, width, x, y);
        }
    }
    Ok(Rgba8Image {
        width,
        height,
        pixels,
    })
}

/// Rotates packed RGBA8 pixels exactly by a multiple of 90 degrees.
pub fn rotate_quarter_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    turn: QuarterTurn,
) -> Result<Rgba8Image, ClassicError> {
    validate_input(input, width, height)?;
    let (output_width, output_height) = match turn {
        QuarterTurn::Clockwise90 | QuarterTurn::CounterClockwise90 => (height, width),
        QuarterTurn::Half => (width, height),
    };
    let mut pixels = vec![0; rgba8_len(output_width, output_height)?];
    for source_y in 0..height {
        for source_x in 0..width {
            let (destination_x, destination_y) = match turn {
                QuarterTurn::Clockwise90 => (height - 1 - source_y, source_x),
                QuarterTurn::Half => (width - 1 - source_x, height - 1 - source_y),
                QuarterTurn::CounterClockwise90 => (source_y, width - 1 - source_x),
            };
            copy_pixel(
                input,
                width,
                source_x,
                source_y,
                &mut pixels,
                output_width,
                destination_x,
                destination_y,
            );
        }
    }
    Ok(Rgba8Image {
        width: output_width,
        height: output_height,
        pixels,
    })
}

fn validate_input(input: &[u8], width: u32, height: u32) -> Result<(), ClassicError> {
    let expected = validate_extent(width, height)?;
    if input.len() != expected {
        return Err(ClassicError::InputLength {
            expected,
            actual: input.len(),
        });
    }
    Ok(())
}

fn validate_extent(width: u32, height: u32) -> Result<usize, ClassicError> {
    if width == 0 || height == 0 {
        return Err(ClassicError::InvalidDimensions { width, height });
    }
    rgba8_len(width, height)
}

fn rgba8_len(width: u32, height: u32) -> Result<usize, ClassicError> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(ClassicError::ImageTooLarge)
}

fn validate_border(border: BorderPolicy) -> Result<(), ClassicError> {
    if let BorderPolicy::Constant(components) = border
        && !components
            .into_iter()
            .all(|component| component.is_finite() && (0.0..=1.0).contains(&component))
    {
        return Err(ClassicError::InvalidBorderConstant);
    }
    Ok(())
}

fn map_luminance(input: &[u8], transform: impl Fn(u8) -> u8) -> Vec<u8> {
    let mut output = Vec::with_capacity(input.len());
    for pixel in input.as_chunks::<4>().0 {
        let value = transform(luma(pixel));
        output.extend_from_slice(&[value, value, value, pixel[3]]);
    }
    output
}

fn luma(pixel: &[u8]) -> u8 {
    let weighted =
        u32::from(pixel[0]) * 77 + u32::from(pixel[1]) * 150 + u32::from(pixel[2]) * 29 + 128;
    (weighted >> 8) as u8
}

fn sample_luma(input: &[u8], width: u32, height: u32, x: i64, y: i64, border: BorderPolicy) -> u8 {
    match (
        map_border_coordinate(x, width, border),
        map_border_coordinate(y, height, border),
    ) {
        (Some(x), Some(y)) => luma(&input[pixel_offset(width, x, y)..][..4]),
        _ => match border {
            BorderPolicy::Constant(value) => luma(&[
                normalized_to_u8(value[0]),
                normalized_to_u8(value[1]),
                normalized_to_u8(value[2]),
                normalized_to_u8(value[3]),
            ]),
            BorderPolicy::Transparent => 0,
            BorderPolicy::Clamp | BorderPolicy::Mirror | BorderPolicy::Wrap => unreachable!(),
        },
    }
}

fn map_border_coordinate(coordinate: i64, size: u32, border: BorderPolicy) -> Option<u32> {
    let size = i64::from(size);
    if (0..size).contains(&coordinate) {
        return Some(coordinate as u32);
    }
    match border {
        BorderPolicy::Clamp => Some(coordinate.clamp(0, size - 1) as u32),
        BorderPolicy::Wrap => Some(coordinate.rem_euclid(size) as u32),
        BorderPolicy::Mirror => {
            if size == 1 {
                Some(0)
            } else {
                let period = size * 2 - 2;
                let reflected = coordinate.rem_euclid(period);
                Some(if reflected < size {
                    reflected
                } else {
                    period - reflected
                } as u32)
            }
        }
        BorderPolicy::Constant(_) | BorderPolicy::Transparent => None,
    }
}

fn normalized_to_u8(value: f32) -> u8 {
    (value * 255.0).round() as u8
}

fn palette_anchors(palette: PseudocolorPalette) -> &'static [[u8; 3]; 5] {
    match palette {
        PseudocolorPalette::Turbo => &[
            [48, 18, 59],
            [40, 125, 235],
            [164, 252, 60],
            [251, 126, 33],
            [122, 4, 3],
        ],
        PseudocolorPalette::Viridis => &[
            [68, 1, 84],
            [59, 82, 139],
            [33, 145, 140],
            [94, 201, 98],
            [253, 231, 37],
        ],
        PseudocolorPalette::Inferno => &[
            [0, 0, 4],
            [87, 16, 110],
            [188, 55, 84],
            [249, 142, 9],
            [252, 255, 164],
        ],
    }
}

fn interpolate_palette(anchors: &[[u8; 3]; 5], value: u8) -> [u8; 3] {
    if value == 255 {
        return anchors[4];
    }
    let scaled = u16::from(value) * 4;
    let segment = usize::from(scaled / 255);
    let fraction = scaled % 255;
    std::array::from_fn(|channel| {
        let start = u16::from(anchors[segment][channel]);
        let end = u16::from(anchors[segment + 1][channel]);
        ((start * (255 - fraction) + end * fraction + 127) / 255) as u8
    })
}

fn source_coordinate(destination: u32, source_extent: u32, destination_extent: u32) -> f32 {
    ((destination as f32 + 0.5) * source_extent as f32 / destination_extent as f32) - 0.5
}

fn nearest_sample(input: &[u8], width: u32, height: u32, x: f32, y: f32) -> [u8; 4] {
    let x = (x.round() as i64).clamp(0, i64::from(width) - 1) as u32;
    let y = (y.round() as i64).clamp(0, i64::from(height) - 1) as u32;
    input[pixel_offset(width, x, y)..][..4]
        .try_into()
        .expect("validated RGBA8 pixel")
}

fn bilinear_premultiplied_sample(input: &[u8], width: u32, height: u32, x: f32, y: f32) -> [u8; 4] {
    let x0 = x.floor() as i64;
    let y0 = y.floor() as i64;
    let tx = x - x0 as f32;
    let ty = y - y0 as f32;
    let mut premultiplied = [0.0_f32; 3];
    let mut alpha = 0.0_f32;
    for (sample_y, weight_y) in [(y0, 1.0 - ty), (y0 + 1, ty)] {
        for (sample_x, weight_x) in [(x0, 1.0 - tx), (x0 + 1, tx)] {
            let weight = weight_x * weight_y;
            let pixel = nearest_sample(input, width, height, sample_x as f32, sample_y as f32);
            let sample_alpha = pixel[3] as f32 / 255.0;
            alpha += sample_alpha * weight;
            for channel in 0..3 {
                premultiplied[channel] += pixel[channel] as f32 / 255.0 * sample_alpha * weight;
            }
        }
    }
    let rgb = if alpha > 0.0 {
        std::array::from_fn(|channel| normalized_to_u8(premultiplied[channel] / alpha))
    } else {
        [0; 3]
    };
    [rgb[0], rgb[1], rgb[2], normalized_to_u8(alpha)]
}

fn pixel_offset(width: u32, x: u32, y: u32) -> usize {
    (y as usize * width as usize + x as usize) * 4
}

#[allow(clippy::too_many_arguments)]
fn copy_pixel(
    source: &[u8],
    source_width: u32,
    source_x: u32,
    source_y: u32,
    destination: &mut [u8],
    destination_width: u32,
    destination_x: u32,
    destination_y: u32,
) {
    let source_offset = pixel_offset(source_width, source_x, source_y);
    let destination_offset = pixel_offset(destination_width, destination_x, destination_y);
    destination[destination_offset..destination_offset + 4]
        .copy_from_slice(&source[source_offset..source_offset + 4]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use fluxen_core::BorderPolicy;

    fn fixture(width: u32, height: u32) -> Vec<u8> {
        let mut pixels = Vec::with_capacity(width as usize * height as usize * 4);
        for y in 0..height {
            for x in 0..width {
                pixels.extend_from_slice(&[
                    (x * 13 + y * 7) as u8,
                    (x * 3 + y * 17) as u8,
                    (x * 11 + y * 5) as u8,
                    (31 + x * 9 + y * 3) as u8,
                ]);
            }
        }
        pixels
    }

    #[test]
    fn pointwise_operations_handle_one_pixel_and_preserve_alpha() {
        let input = [100, 150, 200, 37];

        assert_eq!(grayscale_rgba8(&input, 1, 1).unwrap(), [141, 141, 141, 37]);
        assert_eq!(negative_rgba8(&input, 1, 1).unwrap(), [155, 105, 55, 37]);
        assert_eq!(
            threshold_rgba8(&input, 1, 1, 140).unwrap(),
            [255, 255, 255, 37]
        );
        assert_eq!(threshold_rgba8(&input, 1, 1, 142).unwrap(), [0, 0, 0, 37]);
    }

    #[test]
    fn pointwise_operations_cover_non_aligned_extents() {
        let input = fixture(17, 9);

        for output in [
            grayscale_rgba8(&input, 17, 9).unwrap(),
            negative_rgba8(&input, 17, 9).unwrap(),
            threshold_rgba8(&input, 17, 9, 96).unwrap(),
            pseudocolor_rgba8(&input, 17, 9, PseudocolorPalette::Turbo).unwrap(),
        ] {
            assert_eq!(output.len(), input.len());
            assert!(
                output
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(input.as_chunks::<4>().0)
                    .all(|(output, input)| output[3] == input[3])
            );
        }
    }

    #[test]
    fn invalid_rgba8_input_returns_typed_errors() {
        assert_eq!(
            grayscale_rgba8(&[0; 3], 1, 1),
            Err(ClassicError::InputLength {
                expected: 4,
                actual: 3,
            })
        );
        assert_eq!(
            negative_rgba8(&[], 0, 1),
            Err(ClassicError::InvalidDimensions {
                width: 0,
                height: 1,
            })
        );
    }

    #[test]
    fn adaptive_threshold_uses_local_luminance_and_preserves_alpha() {
        let input = [
            10, 10, 10, 1, 10, 10, 10, 2, 10, 10, 10, 3, 10, 10, 10, 4, 240, 240, 240, 99, 10, 10,
            10, 6, 10, 10, 10, 7, 10, 10, 10, 8, 10, 10, 10, 9,
        ];
        let config = AdaptiveThreshold::new(1, 0, BorderPolicy::Clamp).unwrap();

        let output = adaptive_threshold_rgba8(&input, 3, 3, config).unwrap();

        assert_eq!(&output[16..20], &[255, 255, 255, 99]);
        assert_eq!(&output[0..4], &[0, 0, 0, 1]);
        assert!(
            output
                .as_chunks::<4>()
                .0
                .iter()
                .zip(input.as_chunks::<4>().0)
                .all(|(output, input)| output[3] == input[3])
        );
        assert_eq!(
            AdaptiveThreshold::new(0, 0, BorderPolicy::Clamp),
            Err(ClassicError::InvalidAdaptiveRadius { radius: 0 })
        );
    }

    #[test]
    fn neighborhood_operations_honor_each_border_policy() {
        let input = [64, 64, 64, 77];
        let expected = [
            (BorderPolicy::Clamp, 0),
            (BorderPolicy::Mirror, 0),
            (BorderPolicy::Wrap, 0),
            (BorderPolicy::Constant([1.0, 1.0, 1.0, 1.0]), 255),
            (BorderPolicy::Transparent, 255),
        ];

        for (border, magnitude) in expected {
            let output = laplacian_rgba8(&input, 1, 1, border).unwrap();
            assert_eq!(output, [magnitude, magnitude, magnitude, 77]);
        }
    }

    #[test]
    fn laplacian_detects_an_impulse_without_modifying_alpha() {
        let input = [
            0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 255, 255, 255, 42, 0, 0, 0, 6, 0, 0, 0,
            7, 0, 0, 0, 8, 0, 0, 0, 9,
        ];

        let output = laplacian_rgba8(&input, 3, 3, BorderPolicy::Clamp).unwrap();

        assert_eq!(&output[16..20], &[255, 255, 255, 42]);
        assert_eq!(&output[4..8], &[255, 255, 255, 2]);
        assert_eq!(output[3], 1);
    }

    #[test]
    fn pseudocolor_maps_luminance_to_named_palette_and_preserves_alpha() {
        let input = [0, 0, 0, 11, 255, 255, 255, 22];

        let output = pseudocolor_rgba8(&input, 2, 1, PseudocolorPalette::Turbo).unwrap();

        assert_eq!(&output[0..4], &[48, 18, 59, 11]);
        assert_eq!(&output[4..8], &[122, 4, 3, 22]);
    }

    #[test]
    fn crop_returns_the_selected_extent_and_pixels() {
        let input = fixture(4, 3);

        let output = crop_rgba8(&input, 4, 3, CropRect::new(1, 1, 2, 2)).unwrap();

        assert_eq!((output.width, output.height), (2, 2));
        assert_eq!(
            output.pixels,
            [
                20, 20, 16, 43, 33, 23, 27, 52, 27, 37, 21, 46, 40, 40, 32, 55,
            ]
        );
        assert_eq!(
            crop_rgba8(&input, 4, 3, CropRect::new(3, 2, 2, 1)),
            Err(ClassicError::CropOutOfBounds {
                image_width: 4,
                image_height: 3,
                rect: CropRect::new(3, 2, 2, 1),
            })
        );
    }

    #[test]
    fn resize_nearest_uses_pixel_centers_and_supports_non_aligned_output() {
        let input = [
            255, 0, 0, 10, 0, 255, 0, 20, 0, 0, 255, 30, 255, 255, 255, 40,
        ];

        let output = resize_rgba8(&input, 2, 2, 3, 5, ResizeFilter::Nearest).unwrap();

        assert_eq!((output.width, output.height), (3, 5));
        assert_eq!(
            &output.pixels[0..12],
            &[255, 0, 0, 10, 0, 255, 0, 20, 0, 255, 0, 20]
        );
        assert_eq!(
            &output.pixels[48..60],
            &[0, 0, 255, 30, 255, 255, 255, 40, 255, 255, 255, 40]
        );
    }

    #[test]
    fn bilinear_resize_interpolates_premultiplied_alpha_without_color_halos() {
        let input = [255, 0, 0, 0, 0, 0, 255, 255];

        let output = resize_rgba8(&input, 2, 1, 3, 1, ResizeFilter::Bilinear).unwrap();

        assert_eq!(&output.pixels[4..8], &[0, 0, 255, 128]);
    }

    #[test]
    fn flip_supports_horizontal_vertical_and_both_axes() {
        let input = [1, 0, 0, 10, 2, 0, 0, 20, 3, 0, 0, 30, 4, 0, 0, 40];

        assert_eq!(
            flip_rgba8(&input, 2, 2, FlipAxis::Horizontal)
                .unwrap()
                .pixels,
            [2, 0, 0, 20, 1, 0, 0, 10, 4, 0, 0, 40, 3, 0, 0, 30]
        );
        assert_eq!(
            flip_rgba8(&input, 2, 2, FlipAxis::Vertical).unwrap().pixels,
            [3, 0, 0, 30, 4, 0, 0, 40, 1, 0, 0, 10, 2, 0, 0, 20]
        );
        assert_eq!(
            flip_rgba8(&input, 2, 2, FlipAxis::Both).unwrap().pixels,
            [4, 0, 0, 40, 3, 0, 0, 30, 2, 0, 0, 20, 1, 0, 0, 10]
        );
    }

    #[test]
    fn quarter_turn_rotation_updates_extent_and_orientation() {
        let input = [
            1, 0, 0, 10, 2, 0, 0, 20, 3, 0, 0, 30, 4, 0, 0, 40, 5, 0, 0, 50, 6, 0, 0, 60,
        ];

        let clockwise = rotate_quarter_rgba8(&input, 2, 3, QuarterTurn::Clockwise90).unwrap();
        let half = rotate_quarter_rgba8(&input, 2, 3, QuarterTurn::Half).unwrap();
        let counter_clockwise =
            rotate_quarter_rgba8(&input, 2, 3, QuarterTurn::CounterClockwise90).unwrap();

        assert_eq!((clockwise.width, clockwise.height), (3, 2));
        assert_eq!(red_values(&clockwise.pixels), [5, 3, 1, 6, 4, 2]);
        assert_eq!((half.width, half.height), (2, 3));
        assert_eq!(red_values(&half.pixels), [6, 5, 4, 3, 2, 1]);
        assert_eq!((counter_clockwise.width, counter_clockwise.height), (3, 2));
        assert_eq!(red_values(&counter_clockwise.pixels), [2, 4, 6, 1, 3, 5]);
    }

    fn red_values(pixels: &[u8]) -> Vec<u8> {
        pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| pixel[0])
            .collect()
    }
}
