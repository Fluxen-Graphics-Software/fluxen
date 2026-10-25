//! Explicit color profiles and deterministic reference conversions.

use motionforge_core::AlphaMode;

use crate::{ColorEffectError, TransferFunction};

/// RGB primaries used by common production image and video workflows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorPrimaries {
    /// Rec. 709 / sRGB primaries with a D65 white point.
    Rec709,
    /// Rec. 2020 wide-gamut primaries with a D65 white point.
    Rec2020,
    /// Display P3 primaries with a D65 white point.
    DisplayP3,
}

/// Nominal code-value range of an RGB image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorRange {
    /// Code values span the complete normalized range.
    Full,
    /// Video-range RGB uses 16/255 as black and 235/255 as white.
    Limited,
}

/// A complete RGB interpretation for a color-managed conversion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorProfile {
    /// RGB primaries and white point.
    pub primaries: ColorPrimaries,
    /// Transfer function applied to stored RGB values.
    pub transfer: TransferFunction,
    /// Nominal code-value range.
    pub range: ColorRange,
}

impl ColorProfile {
    /// Returns the standard sRGB display profile.
    pub const fn srgb() -> Self {
        Self {
            primaries: ColorPrimaries::Rec709,
            transfer: TransferFunction::Srgb,
            range: ColorRange::Full,
        }
    }

    /// Returns a Rec. 709 video profile.
    pub const fn rec709() -> Self {
        Self {
            primaries: ColorPrimaries::Rec709,
            transfer: TransferFunction::Srgb,
            range: ColorRange::Full,
        }
    }

    /// Returns a wide-gamut Rec. 2020 profile using PQ.
    pub const fn rec2020() -> Self {
        Self {
            primaries: ColorPrimaries::Rec2020,
            transfer: TransferFunction::Pq,
            range: ColorRange::Full,
        }
    }

    /// Returns a Display P3 profile using the sRGB transfer function.
    pub const fn display_p3() -> Self {
        Self {
            primaries: ColorPrimaries::DisplayP3,
            transfer: TransferFunction::Srgb,
            range: ColorRange::Full,
        }
    }

    /// Returns this profile with an explicit nominal range.
    pub const fn with_range(self, range: ColorRange) -> Self {
        Self { range, ..self }
    }

    /// Returns this profile with an explicit transfer function.
    pub const fn with_transfer(self, transfer: TransferFunction) -> Self {
        Self { transfer, ..self }
    }
}

/// CPU reference transform between two explicit RGB profiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorTransform {
    /// Profile used to interpret input RGB values.
    pub input: ColorProfile,
    /// Profile used to encode output RGB values.
    pub output: ColorProfile,
    /// Alpha interpretation of the input pixels.
    pub input_alpha: AlphaMode,
    /// Alpha interpretation of the output pixels.
    pub output_alpha: AlphaMode,
}

impl ColorTransform {
    /// Creates a straight-alpha transform between two profiles.
    pub const fn new(input: ColorProfile, output: ColorProfile) -> Self {
        Self {
            input,
            output,
            input_alpha: AlphaMode::Straight,
            output_alpha: AlphaMode::Straight,
        }
    }

    /// Sets the alpha interpretation for both sides of the transform.
    pub const fn with_alpha_modes(mut self, input: AlphaMode, output: AlphaMode) -> Self {
        self.input_alpha = input;
        self.output_alpha = output;
        self
    }

    /// Converts a tightly packed RGBA8 image using the normative host reference path.
    pub fn apply_rgba8(
        self,
        input: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, ColorEffectError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(ColorEffectError::ImageTooLarge)?;
        if input.len() != expected {
            return Err(ColorEffectError::InputLength {
                expected,
                actual: input.len(),
            });
        }
        let matrix = multiply3(
            inverse3(primaries_matrix(self.output.primaries)),
            primaries_matrix(self.input.primaries),
        );
        let (pixels, _) = input.as_chunks::<4>();
        Ok(pixels
            .iter()
            .flat_map(|pixel| {
                let alpha = pixel[3] as f32 / 255.0;
                let mut rgb = [
                    pixel[0] as f32 / 255.0,
                    pixel[1] as f32 / 255.0,
                    pixel[2] as f32 / 255.0,
                ];
                if self.input_alpha == AlphaMode::Premultiplied && alpha > 0.0 {
                    for channel in &mut rgb {
                        *channel /= alpha;
                    }
                }
                for channel in &mut rgb {
                    *channel = unrange(*channel, self.input.range);
                    *channel = self.input.transfer.decode(*channel);
                }
                rgb = mul3(matrix, rgb);
                for channel in &mut rgb {
                    *channel = self.output.transfer.encode(*channel);
                    *channel = range(*channel, self.output.range);
                }
                if self.output_alpha == AlphaMode::Premultiplied {
                    for channel in &mut rgb {
                        *channel *= alpha;
                    }
                }
                [
                    (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                    pixel[3],
                ]
            })
            .collect())
    }
}

fn range(value: f32, color_range: ColorRange) -> f32 {
    match color_range {
        ColorRange::Full => value,
        ColorRange::Limited => 16.0 / 255.0 + value * 219.0 / 255.0,
    }
}

fn unrange(value: f32, color_range: ColorRange) -> f32 {
    match color_range {
        ColorRange::Full => value,
        ColorRange::Limited => ((value * 255.0 - 16.0) / 219.0).clamp(0.0, 1.0),
    }
}

fn primaries_matrix(primaries: ColorPrimaries) -> [[f32; 3]; 3] {
    match primaries {
        ColorPrimaries::Rec709 => [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.119_192, 0.9503041],
        ],
        ColorPrimaries::Rec2020 => [
            [0.636_958, 0.1446169, 0.1688809],
            [0.2627002, 0.6779981, 0.0593017],
            [0.0000000, 0.0280727, 1.0609851],
        ],
        ColorPrimaries::DisplayP3 => [
            [0.48657095, 0.26566769, 0.19821729],
            [0.22897456, 0.69173852, 0.07928691],
            [0.00000000, 0.04511338, 1.043_944_4],
        ],
    }
}

fn inverse3(matrix: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let det = matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0]);
    let inv = 1.0 / det;
    [
        [
            (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1]) * inv,
            (matrix[0][2] * matrix[2][1] - matrix[0][1] * matrix[2][2]) * inv,
            (matrix[0][1] * matrix[1][2] - matrix[0][2] * matrix[1][1]) * inv,
        ],
        [
            (matrix[1][2] * matrix[2][0] - matrix[1][0] * matrix[2][2]) * inv,
            (matrix[0][0] * matrix[2][2] - matrix[0][2] * matrix[2][0]) * inv,
            (matrix[0][2] * matrix[1][0] - matrix[0][0] * matrix[1][2]) * inv,
        ],
        [
            (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0]) * inv,
            (matrix[0][1] * matrix[2][0] - matrix[0][0] * matrix[2][1]) * inv,
            (matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]) * inv,
        ],
    ]
}

fn multiply3(left: [[f32; 3]; 3], right: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut output = [[0.0; 3]; 3];
    for row in 0..3 {
        for column in 0..3 {
            output[row][column] = (0..3)
                .map(|index| left[row][index] * right[index][column])
                .sum();
        }
    }
    output
}

fn mul3(matrix: [[f32; 3]; 3], value: [f32; 3]) -> [f32; 3] {
    [
        matrix[0][0] * value[0] + matrix[0][1] * value[1] + matrix[0][2] * value[2],
        matrix[1][0] * value[0] + matrix[1][1] * value[1] + matrix[1][2] * value[2],
        matrix[2][0] * value[0] + matrix[2][1] * value[1] + matrix[2][2] * value[2],
    ]
}
