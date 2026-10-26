//! Deterministic backend-neutral morphology references for packed RGBA8 images.

use motionforge_core::BorderPolicy;

/// Largest supported horizontal or vertical morphology radius.
pub const MAX_MORPHOLOGY_RADIUS: u32 = 255;

/// Horizontal and vertical radius of a rectangular structuring element.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MorphologyRadius {
    /// Horizontal radius in pixels.
    pub x: u32,
    /// Vertical radius in pixels.
    pub y: u32,
}

impl MorphologyRadius {
    /// Creates a validated rectangular radius.
    pub fn new(x: u32, y: u32) -> Result<Self, MorphologyError> {
        if x > MAX_MORPHOLOGY_RADIUS || y > MAX_MORPHOLOGY_RADIUS {
            return Err(MorphologyError::RadiusTooLarge {
                maximum: MAX_MORPHOLOGY_RADIUS,
                x,
                y,
            });
        }
        Ok(Self { x, y })
    }

    /// Creates a square radius.
    pub fn square(radius: u32) -> Result<Self, MorphologyError> {
        Self::new(radius, radius)
    }
}

/// Selects how RGB channels participate in morphology.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MorphologyChannelPolicy {
    /// Convert RGB to deterministic Rec. 709-like luminance and write it to all RGB channels.
    Luminance,
    /// Process red, green, and blue independently.
    PerChannel,
}

/// Selects how alpha participates in morphology.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MorphologyAlphaPolicy {
    /// Copy alpha from the source pixel without neighborhood processing.
    Preserve,
    /// Write fully opaque alpha.
    Opaque,
    /// Process alpha with the same grayscale or binary operation as color.
    Process,
}

/// Configuration for binary morphology over packed RGBA8 images.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BinaryMorphologyConfig {
    /// Values greater than or equal to this threshold are foreground.
    pub threshold: u8,
    /// RGB channel interpretation.
    pub channels: MorphologyChannelPolicy,
    /// Alpha handling.
    pub alpha: MorphologyAlphaPolicy,
    /// Rectangular structuring-element radius.
    pub radius: MorphologyRadius,
    /// Out-of-bounds sampling behavior.
    pub border: BorderPolicy,
}

impl BinaryMorphologyConfig {
    /// Creates binary morphology with luminance RGB, preserved alpha, and clamped borders.
    pub const fn new(threshold: u8, radius: MorphologyRadius) -> Self {
        Self {
            threshold,
            channels: MorphologyChannelPolicy::Luminance,
            alpha: MorphologyAlphaPolicy::Preserve,
            radius,
            border: BorderPolicy::Clamp,
        }
    }
}

/// Configuration for grayscale morphology over packed RGBA8 images.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrayscaleMorphologyConfig {
    /// RGB channel interpretation.
    pub channels: MorphologyChannelPolicy,
    /// Alpha handling.
    pub alpha: MorphologyAlphaPolicy,
    /// Rectangular structuring-element radius.
    pub radius: MorphologyRadius,
    /// Out-of-bounds sampling behavior.
    pub border: BorderPolicy,
}

impl GrayscaleMorphologyConfig {
    /// Creates grayscale morphology with luminance RGB, preserved alpha, and clamped borders.
    pub const fn new(radius: MorphologyRadius) -> Self {
        Self {
            channels: MorphologyChannelPolicy::Luminance,
            alpha: MorphologyAlphaPolicy::Preserve,
            radius,
            border: BorderPolicy::Clamp,
        }
    }
}

/// Selects binary or grayscale morphology without erasing its typed configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MorphologyConfig {
    /// Threshold samples before applying morphology.
    Binary(BinaryMorphologyConfig),
    /// Apply morphology directly to 8-bit sample values.
    Grayscale(GrayscaleMorphologyConfig),
}

impl From<BinaryMorphologyConfig> for MorphologyConfig {
    fn from(config: BinaryMorphologyConfig) -> Self {
        Self::Binary(config)
    }
}

impl From<GrayscaleMorphologyConfig> for MorphologyConfig {
    fn from(config: GrayscaleMorphologyConfig) -> Self {
        Self::Grayscale(config)
    }
}

/// Errors returned by RGBA8 morphology references.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MorphologyError {
    /// Width and height must both be non-zero.
    InvalidDimensions { width: u32, height: u32 },
    /// The packed input length does not match the image extent.
    InputLength { expected: usize, actual: usize },
    /// Computing the packed image size overflowed `usize`.
    ImageTooLarge,
    /// A structuring radius exceeded the deterministic implementation limit.
    RadiusTooLarge { maximum: u32, x: u32, y: u32 },
}

impl std::fmt::Display for MorphologyError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidDimensions { width, height } => {
                write!(
                    formatter,
                    "morphology dimensions must be non-zero, got {width}x{height}"
                )
            }
            Self::InputLength { expected, actual } => {
                write!(
                    formatter,
                    "morphology input contains {actual} bytes, expected {expected}"
                )
            }
            Self::ImageTooLarge => formatter.write_str("morphology image size overflowed usize"),
            Self::RadiusTooLarge { maximum, x, y } => write!(
                formatter,
                "morphology radius ({x}, {y}) exceeds the maximum {maximum}"
            ),
        }
    }
}

impl std::error::Error for MorphologyError {}

/// Dilates a packed RGBA8 image with a rectangular structuring element.
pub fn dilate_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: impl Into<MorphologyConfig>,
) -> Result<Vec<u8>, MorphologyError> {
    morphology_rgba8(
        input,
        width,
        height,
        config.into(),
        MorphologyExtreme::Maximum,
    )
}

/// Erodes a packed RGBA8 image with a rectangular structuring element.
pub fn erode_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: impl Into<MorphologyConfig>,
) -> Result<Vec<u8>, MorphologyError> {
    morphology_rgba8(
        input,
        width,
        height,
        config.into(),
        MorphologyExtreme::Minimum,
    )
}

/// Applies erosion followed by dilation.
pub fn opening_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: impl Into<MorphologyConfig>,
) -> Result<Vec<u8>, MorphologyError> {
    let config = config.into();
    let eroded = morphology_rgba8(input, width, height, config, MorphologyExtreme::Minimum)?;
    morphology_rgba8(&eroded, width, height, config, MorphologyExtreme::Maximum)
}

/// Applies dilation followed by erosion.
pub fn closing_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: impl Into<MorphologyConfig>,
) -> Result<Vec<u8>, MorphologyError> {
    let config = config.into();
    let dilated = morphology_rgba8(input, width, height, config, MorphologyExtreme::Maximum)?;
    morphology_rgba8(&dilated, width, height, config, MorphologyExtreme::Minimum)
}

/// Computes the morphological gradient as dilation minus erosion.
pub fn morphological_gradient_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: impl Into<MorphologyConfig>,
) -> Result<Vec<u8>, MorphologyError> {
    let config = config.into();
    let dilated = morphology_rgba8(input, width, height, config, MorphologyExtreme::Maximum)?;
    let eroded = morphology_rgba8(input, width, height, config, MorphologyExtreme::Minimum)?;
    Ok(subtract_images(&dilated, &eroded, input, config))
}

/// Computes the white top-hat transform as input minus opening.
pub fn top_hat_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: impl Into<MorphologyConfig>,
) -> Result<Vec<u8>, MorphologyError> {
    let config = config.into();
    let opened = opening_rgba8(input, width, height, config)?;
    let projected = project_input(input, config);
    Ok(subtract_images(&projected, &opened, input, config))
}

/// Computes the black-hat transform as closing minus input.
pub fn black_hat_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: impl Into<MorphologyConfig>,
) -> Result<Vec<u8>, MorphologyError> {
    let config = config.into();
    let closed = closing_rgba8(input, width, height, config)?;
    let projected = project_input(input, config);
    Ok(subtract_images(&closed, &projected, input, config))
}

#[derive(Clone, Copy)]
enum MorphologyExtreme {
    Minimum,
    Maximum,
}

impl MorphologyExtreme {
    fn seed(self) -> u8 {
        match self {
            Self::Minimum => u8::MAX,
            Self::Maximum => u8::MIN,
        }
    }

    fn combine(self, current: u8, sample: u8) -> u8 {
        match self {
            Self::Minimum => current.min(sample),
            Self::Maximum => current.max(sample),
        }
    }
}

fn morphology_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: MorphologyConfig,
    extreme: MorphologyExtreme,
) -> Result<Vec<u8>, MorphologyError> {
    validate_input(input, width, height)?;
    let channels = config.channels();
    let alpha = config.alpha();
    let neighborhood = Neighborhood {
        input,
        width,
        height,
        config,
    };
    let mut output = vec![0; input.len()];

    for y in 0..height {
        for x in 0..width {
            let destination = (y as usize * width as usize + x as usize) * 4;
            let x = i64::from(x);
            let y = i64::from(y);
            match channels {
                MorphologyChannelPolicy::Luminance => {
                    let value = neighborhood.extreme(x, y, extreme, SampleChannel::Luminance);
                    output[destination..destination + 3].fill(value);
                }
                MorphologyChannelPolicy::PerChannel => {
                    for channel in 0..3 {
                        output[destination + channel] =
                            neighborhood.extreme(x, y, extreme, SampleChannel::Packed(channel));
                    }
                }
            }
            output[destination + 3] = match alpha {
                MorphologyAlphaPolicy::Preserve => input[destination + 3],
                MorphologyAlphaPolicy::Opaque => u8::MAX,
                MorphologyAlphaPolicy::Process => {
                    neighborhood.extreme(x, y, extreme, SampleChannel::Packed(3))
                }
            };
        }
    }

    Ok(output)
}

#[derive(Clone, Copy)]
enum SampleChannel {
    Luminance,
    Packed(usize),
}

struct Neighborhood<'a> {
    input: &'a [u8],
    width: u32,
    height: u32,
    config: MorphologyConfig,
}

impl Neighborhood<'_> {
    fn extreme(&self, x: i64, y: i64, extreme: MorphologyExtreme, channel: SampleChannel) -> u8 {
        let radius = self.config.radius();
        let mut result = extreme.seed();
        for offset_y in -i64::from(radius.y)..=i64::from(radius.y) {
            for offset_x in -i64::from(radius.x)..=i64::from(radius.x) {
                let pixel = sample_rgba8(
                    self.input,
                    self.width,
                    self.height,
                    x + offset_x,
                    y + offset_y,
                    self.config.border(),
                );
                let sample = match channel {
                    SampleChannel::Luminance => luminance(pixel),
                    SampleChannel::Packed(index) => pixel[index],
                };
                result = extreme.combine(result, self.config.map_sample(sample));
            }
        }
        result
    }
}

impl MorphologyConfig {
    fn radius(self) -> MorphologyRadius {
        match self {
            Self::Binary(config) => config.radius,
            Self::Grayscale(config) => config.radius,
        }
    }

    fn channels(self) -> MorphologyChannelPolicy {
        match self {
            Self::Binary(config) => config.channels,
            Self::Grayscale(config) => config.channels,
        }
    }

    fn alpha(self) -> MorphologyAlphaPolicy {
        match self {
            Self::Binary(config) => config.alpha,
            Self::Grayscale(config) => config.alpha,
        }
    }

    fn border(self) -> BorderPolicy {
        match self {
            Self::Binary(config) => config.border,
            Self::Grayscale(config) => config.border,
        }
    }

    fn map_sample(self, sample: u8) -> u8 {
        match self {
            Self::Binary(config) => {
                if sample >= config.threshold {
                    u8::MAX
                } else {
                    u8::MIN
                }
            }
            Self::Grayscale(_) => sample,
        }
    }
}

fn validate_input(input: &[u8], width: u32, height: u32) -> Result<(), MorphologyError> {
    if width == 0 || height == 0 {
        return Err(MorphologyError::InvalidDimensions { width, height });
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(MorphologyError::ImageTooLarge)?;
    if input.len() != expected {
        return Err(MorphologyError::InputLength {
            expected,
            actual: input.len(),
        });
    }
    Ok(())
}

fn sample_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    x: i64,
    y: i64,
    border: BorderPolicy,
) -> [u8; 4] {
    let mapped_x = map_border_coordinate(x, i64::from(width), border);
    let mapped_y = map_border_coordinate(y, i64::from(height), border);
    match (mapped_x, mapped_y) {
        (Some(mapped_x), Some(mapped_y)) => {
            let index = (mapped_y as usize * width as usize + mapped_x as usize) * 4;
            input[index..index + 4].try_into().expect("RGBA8 pixel")
        }
        _ => match border {
            BorderPolicy::Constant(value) => value.map(normalized_to_u8),
            BorderPolicy::Transparent
            | BorderPolicy::Clamp
            | BorderPolicy::Mirror
            | BorderPolicy::Wrap => [0; 4],
        },
    }
}

fn map_border_coordinate(coordinate: i64, size: i64, border: BorderPolicy) -> Option<i64> {
    if coordinate >= 0 && coordinate < size {
        return Some(coordinate);
    }
    match border {
        BorderPolicy::Clamp => Some(coordinate.clamp(0, size - 1)),
        BorderPolicy::Wrap => Some(coordinate.rem_euclid(size)),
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
                })
            }
        }
        BorderPolicy::Constant(_) | BorderPolicy::Transparent => None,
    }
}

fn normalized_to_u8(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn luminance(pixel: [u8; 4]) -> u8 {
    let weighted =
        u32::from(pixel[0]) * 54 + u32::from(pixel[1]) * 183 + u32::from(pixel[2]) * 19 + 128;
    (weighted >> 8) as u8
}

fn project_input(input: &[u8], config: MorphologyConfig) -> Vec<u8> {
    let mut output = Vec::with_capacity(input.len());
    let (pixels, remainder) = input.as_chunks::<4>();
    debug_assert!(remainder.is_empty());
    for pixel in pixels {
        match config.channels() {
            MorphologyChannelPolicy::Luminance => {
                let value = config.map_sample(luminance([pixel[0], pixel[1], pixel[2], pixel[3]]));
                output.extend_from_slice(&[value, value, value]);
            }
            MorphologyChannelPolicy::PerChannel => {
                output.extend(pixel[..3].iter().map(|sample| config.map_sample(*sample)));
            }
        }
        output.push(match config.alpha() {
            MorphologyAlphaPolicy::Preserve => pixel[3],
            MorphologyAlphaPolicy::Opaque => u8::MAX,
            MorphologyAlphaPolicy::Process => config.map_sample(pixel[3]),
        });
    }
    output
}

fn subtract_images(
    minuend: &[u8],
    subtrahend: &[u8],
    source: &[u8],
    config: MorphologyConfig,
) -> Vec<u8> {
    let mut output = minuend
        .iter()
        .zip(subtrahend)
        .map(|(high, low)| high.saturating_sub(*low))
        .collect::<Vec<_>>();
    let (output_pixels, output_remainder) = output.as_chunks_mut::<4>();
    let (source_pixels, source_remainder) = source.as_chunks::<4>();
    debug_assert!(output_remainder.is_empty());
    debug_assert!(source_remainder.is_empty());
    for (pixel, source_pixel) in output_pixels.iter_mut().zip(source_pixels) {
        pixel[3] = match config.alpha() {
            MorphologyAlphaPolicy::Preserve => source_pixel[3],
            MorphologyAlphaPolicy::Opaque => u8::MAX,
            MorphologyAlphaPolicy::Process => pixel[3],
        };
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grayscale_row(values: &[u8], alpha: u8) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| [*value, *value, *value, alpha])
            .collect()
    }

    fn repeated_grayscale_rows(values: &[u8], rows: usize, alpha: u8) -> Vec<u8> {
        std::iter::repeat_n(grayscale_row(values, alpha), rows)
            .flatten()
            .collect()
    }

    fn binary_config() -> BinaryMorphologyConfig {
        BinaryMorphologyConfig::new(128, MorphologyRadius::square(1).unwrap())
    }

    fn grayscale_horizontal_config() -> GrayscaleMorphologyConfig {
        GrayscaleMorphologyConfig::new(MorphologyRadius::new(1, 0).unwrap())
    }

    #[test]
    fn rejects_invalid_extent_length_and_radius() {
        assert_eq!(
            MorphologyRadius::new(MAX_MORPHOLOGY_RADIUS + 1, 0),
            Err(MorphologyError::RadiusTooLarge {
                maximum: MAX_MORPHOLOGY_RADIUS,
                x: MAX_MORPHOLOGY_RADIUS + 1,
                y: 0,
            })
        );
        assert_eq!(
            dilate_rgba8(&[], 0, 1, binary_config()),
            Err(MorphologyError::InvalidDimensions {
                width: 0,
                height: 1,
            })
        );
        assert_eq!(
            erode_rgba8(&[0; 3], 1, 1, binary_config()),
            Err(MorphologyError::InputLength {
                expected: 4,
                actual: 3,
            })
        );
    }

    #[test]
    fn binary_operations_are_deterministic_on_tiny_rgba8_input() {
        let input = grayscale_row(&[0, 0, 0, 0, 255, 0, 0, 0, 0], 73);
        let all_black = grayscale_row(&[0; 9], 73);
        let all_white = grayscale_row(&[255; 9], 73);
        let center_white = input.clone();
        let mut all_except_center = all_white.clone();
        all_except_center[4 * 4] = 0;
        all_except_center[4 * 4 + 1] = 0;
        all_except_center[4 * 4 + 2] = 0;

        assert_eq!(
            dilate_rgba8(&input, 3, 3, binary_config()).unwrap(),
            all_white
        );
        assert_eq!(
            erode_rgba8(&input, 3, 3, binary_config()).unwrap(),
            all_black
        );
        assert_eq!(
            opening_rgba8(&input, 3, 3, binary_config()).unwrap(),
            all_black
        );
        assert_eq!(
            closing_rgba8(&input, 3, 3, binary_config()).unwrap(),
            all_white
        );
        assert_eq!(
            morphological_gradient_rgba8(&input, 3, 3, binary_config()).unwrap(),
            grayscale_row(&[255; 9], 73)
        );
        assert_eq!(
            top_hat_rgba8(&input, 3, 3, binary_config()).unwrap(),
            center_white
        );
        assert_eq!(
            black_hat_rgba8(&input, 3, 3, binary_config()).unwrap(),
            all_except_center
        );
    }

    #[test]
    fn grayscale_operations_cover_non_aligned_five_by_three_input() {
        let input = repeated_grayscale_rows(&[10, 20, 30, 40, 50], 3, 91);
        let config = grayscale_horizontal_config();
        let expected = [
            (
                dilate_rgba8(&input, 5, 3, config).unwrap(),
                [20, 30, 40, 50, 50],
            ),
            (
                erode_rgba8(&input, 5, 3, config).unwrap(),
                [10, 10, 20, 30, 40],
            ),
            (
                opening_rgba8(&input, 5, 3, config).unwrap(),
                [10, 20, 30, 40, 40],
            ),
            (
                closing_rgba8(&input, 5, 3, config).unwrap(),
                [20, 20, 30, 40, 50],
            ),
            (
                morphological_gradient_rgba8(&input, 5, 3, config).unwrap(),
                [10, 20, 20, 20, 10],
            ),
            (
                top_hat_rgba8(&input, 5, 3, config).unwrap(),
                [0, 0, 0, 0, 10],
            ),
            (
                black_hat_rgba8(&input, 5, 3, config).unwrap(),
                [10, 0, 0, 0, 0],
            ),
        ];

        for (actual, row) in expected {
            assert_eq!(actual, repeated_grayscale_rows(&row, 3, 91));
        }
    }

    #[test]
    fn channel_and_alpha_policies_are_explicit() {
        let input = vec![10, 200, 30, 20, 100, 50, 220, 240, 40, 70, 60, 80];
        let mut config = GrayscaleMorphologyConfig::new(MorphologyRadius::new(1, 0).unwrap());
        config.channels = MorphologyChannelPolicy::PerChannel;
        config.alpha = MorphologyAlphaPolicy::Process;

        assert_eq!(
            dilate_rgba8(&input, 3, 1, config).unwrap(),
            vec![100, 200, 220, 240, 100, 200, 220, 240, 100, 70, 220, 240]
        );

        config.alpha = MorphologyAlphaPolicy::Opaque;
        assert_eq!(
            erode_rgba8(&input, 3, 1, config).unwrap(),
            vec![10, 50, 30, 255, 10, 50, 30, 255, 40, 50, 60, 255]
        );
    }

    #[test]
    fn all_border_policies_have_defined_one_pixel_behavior() {
        let input = grayscale_row(&[100], 33);
        let radius = MorphologyRadius::square(1).unwrap();

        for border in [
            BorderPolicy::Clamp,
            BorderPolicy::Mirror,
            BorderPolicy::Wrap,
        ] {
            let mut config = GrayscaleMorphologyConfig::new(radius);
            config.border = border;
            assert_eq!(dilate_rgba8(&input, 1, 1, config).unwrap(), input);
            assert_eq!(erode_rgba8(&input, 1, 1, config).unwrap(), input);
        }

        let mut black = GrayscaleMorphologyConfig::new(radius);
        black.border = BorderPolicy::Transparent;
        assert_eq!(dilate_rgba8(&input, 1, 1, black).unwrap(), input);
        assert_eq!(
            erode_rgba8(&input, 1, 1, black).unwrap(),
            grayscale_row(&[0], 33)
        );

        let mut white = GrayscaleMorphologyConfig::new(radius);
        white.border = BorderPolicy::Constant([1.0; 4]);
        assert_eq!(
            dilate_rgba8(&input, 1, 1, white).unwrap(),
            grayscale_row(&[255], 33)
        );
        assert_eq!(erode_rgba8(&input, 1, 1, white).unwrap(), input);
    }
}
