use super::*;

/// Validated parameters for a normalized RGB levels adjustment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Levels {
    /// Input value mapped to the beginning of the output range.
    pub input_black: f32,
    /// Input value mapped to the end of the output range.
    pub input_white: f32,
    /// Midtone curve exponent.
    pub gamma: f32,
    /// Output value used for the input black point.
    pub output_black: f32,
    /// Output value used for the input white point.
    pub output_white: f32,
}

impl Default for Levels {
    fn default() -> Self {
        Self {
            input_black: 0.0,
            input_white: 1.0,
            gamma: 1.0,
            output_black: 0.0,
            output_white: 1.0,
        }
    }
}

impl Levels {
    /// Creates levels parameters after validating normalized ranges.
    pub fn new(
        input_black: f32,
        input_white: f32,
        gamma: f32,
        output_black: f32,
        output_white: f32,
    ) -> Result<Self, ColorEffectError> {
        let values = [input_black, input_white, gamma, output_black, output_white];
        if values.iter().any(|value| !value.is_finite())
            || !(0.0..=1.0).contains(&input_black)
            || !(0.0..=1.0).contains(&input_white)
            || !(0.0..=1.0).contains(&output_black)
            || !(0.0..=1.0).contains(&output_white)
            || input_white <= input_black
            || output_white < output_black
            || gamma <= 0.0
        {
            return Err(ColorEffectError::InvalidLevels);
        }
        Ok(Self {
            input_black,
            input_white,
            gamma,
            output_black,
            output_white,
        })
    }

    /// Serializes the stable 32-byte uniform payload used by the levels shader.
    pub fn parameters(self) -> Vec<u8> {
        color_parameters([
            self.input_black,
            self.input_white,
            self.gamma,
            0.0,
            self.output_black,
            self.output_white,
            0.0,
            0.0,
        ])
    }
}

/// Five-point per-channel tone curves with fixed, evenly spaced input anchors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Curves {
    /// Output values for the red channel at input values 0, .25, .5, .75, and 1.
    pub red: [f32; 5],
    /// Output values for the green channel at the same input anchors.
    pub green: [f32; 5],
    /// Output values for the blue channel at the same input anchors.
    pub blue: [f32; 5],
}

impl Default for Curves {
    fn default() -> Self {
        Self::identity()
    }
}

impl Curves {
    /// Creates monotonic normalized RGB curves.
    pub fn new(red: [f32; 5], green: [f32; 5], blue: [f32; 5]) -> Result<Self, ColorEffectError> {
        if [red, green, blue]
            .iter()
            .flatten()
            .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
            || [red, green, blue]
                .iter()
                .any(|channel| channel.windows(2).any(|pair| pair[1] < pair[0]))
        {
            return Err(ColorEffectError::InvalidCurves);
        }
        Ok(Self { red, green, blue })
    }

    /// Returns identity curves.
    pub const fn identity() -> Self {
        Self {
            red: [0.0, 0.25, 0.5, 0.75, 1.0],
            green: [0.0, 0.25, 0.5, 0.75, 1.0],
            blue: [0.0, 0.25, 0.5, 0.75, 1.0],
        }
    }

    /// Serializes the three channels as four aligned `vec4` values.
    pub fn parameters(self) -> Vec<u8> {
        [
            [self.red[0], self.red[1], self.red[2], self.red[3]],
            [self.red[4], self.green[0], self.green[1], self.green[2]],
            [self.green[3], self.green[4], self.blue[0], self.blue[1]],
            [self.blue[2], self.blue[3], self.blue[4], 0.0],
        ]
        .into_iter()
        .flatten()
        .flat_map(f32::to_ne_bytes)
        .collect()
    }

    /// Applies the curves to a tightly packed RGBA8 image.
    pub fn apply_rgba8(
        self,
        input: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, ColorEffectError> {
        map_rgba8(input, width, height, |pixel| {
            [
                (interpolate_curve(self.red, pixel[0]).clamp(0.0, 1.0) * 255.0).round() as u8,
                (interpolate_curve(self.green, pixel[1]).clamp(0.0, 1.0) * 255.0).round() as u8,
                (interpolate_curve(self.blue, pixel[2]).clamp(0.0, 1.0) * 255.0).round() as u8,
                (pixel[3].clamp(0.0, 1.0) * 255.0).round() as u8,
            ]
        })
    }

    /// Applies the curves to tightly packed native-endian RGBA32Float samples.
    pub fn apply_rgba32_float_bytes(
        self,
        input: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, ColorEffectError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(16))
            .ok_or(ColorEffectError::ImageTooLarge)?;
        if input.len() != expected {
            return Err(ColorEffectError::InputLength {
                expected,
                actual: input.len(),
            });
        }
        let mut output = Vec::with_capacity(input.len());
        let (pixels, _) = input.as_chunks::<16>();
        for pixel in pixels {
            for channel in 0..4 {
                let value = f32::from_ne_bytes(
                    pixel[channel * 4..channel * 4 + 4]
                        .try_into()
                        .expect("validated RGBA32Float sample width"),
                );
                let mapped = match channel {
                    0 => interpolate_curve_extended(self.red, value),
                    1 => interpolate_curve_extended(self.green, value),
                    2 => interpolate_curve_extended(self.blue, value),
                    _ => value,
                };
                output.extend_from_slice(&mapped.to_ne_bytes());
            }
        }
        Ok(output)
    }
}

/// Validated three-by-three unsharp-mask sharpening amount.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sharpen {
    /// Edge contribution, where zero is identity.
    pub amount: f32,
}

impl Sharpen {
    /// Creates a sharpening configuration in the practical `[0, 4]` range.
    pub fn new(amount: f32) -> Result<Self, ColorEffectError> {
        if !amount.is_finite() || !(0.0..=4.0).contains(&amount) {
            return Err(ColorEffectError::InvalidSharpen);
        }
        Ok(Self { amount })
    }

    /// Serializes the uniform payload used by the sharpening shader.
    pub fn parameters(self) -> Vec<u8> {
        color_parameters([self.amount, 0.0, 0.0, 0.0])
    }

    /// Sharpens RGB with eight neighboring taps, replicating edges and preserving alpha.
    pub fn apply_rgba8(
        self,
        input: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, ColorEffectError> {
        let (width, height) = (width as usize, height as usize);
        let expected = width
            .checked_mul(height)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(ColorEffectError::ImageTooLarge)?;
        if input.len() != expected {
            return Err(ColorEffectError::InputLength {
                expected,
                actual: input.len(),
            });
        }
        let mut output = input.to_vec();
        for y in 0..height {
            for x in 0..width {
                let mut sums = [0.0; 3];
                for dy in -1..=1 {
                    let sample_y = y.saturating_add_signed(dy).min(height - 1);
                    for dx in -1..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let sample_x = x.saturating_add_signed(dx).min(width - 1);
                        let sample = (sample_y * width + sample_x) * 4;
                        for (channel, sum) in sums.iter_mut().enumerate() {
                            *sum += f32::from(input[sample + channel]);
                        }
                    }
                }
                let index = (y * width + x) * 4;
                for (channel, sum) in sums.into_iter().enumerate() {
                    let center = f32::from(input[index + channel]);
                    let detail = center - sum / 8.0;
                    output[index + channel] =
                        (center + detail * self.amount).clamp(0.0, 255.0).round() as u8;
                }
            }
        }
        Ok(output)
    }
}

fn interpolate_curve(points: [f32; 5], value: f32) -> f32 {
    let position = value.clamp(0.0, 1.0) * 4.0;
    let index = (position.floor() as usize).min(3);
    points[index] + (points[index + 1] - points[index]) * (position - index as f32)
}

fn interpolate_curve_extended(points: [f32; 5], value: f32) -> f32 {
    if value > 1.0 {
        return points[4] + (value - 1.0) * (points[4] - points[3]) * 4.0;
    }
    if value < 0.0 {
        return points[0] + value * (points[1] - points[0]) * 4.0;
    }
    interpolate_curve(points, value)
}

/// Validated exposure adjustment measured in photographic stops.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Exposure {
    /// Exposure offset in stops.
    pub stops: f32,
}

/// Validated temporal brightness compensation for deflickering a frame sequence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Deflicker {
    /// Desired normalized mean luminance.
    pub target_luminance: f32,
    /// Blend between the measured correction and the identity correction.
    pub strength: f32,
}

impl Deflicker {
    /// Creates a deflicker policy with normalized target and correction strength.
    pub fn new(target_luminance: f32, strength: f32) -> Result<Self, ColorEffectError> {
        if !target_luminance.is_finite()
            || !(0.0..=1.0).contains(&target_luminance)
            || !strength.is_finite()
            || !(0.0..=1.0).contains(&strength)
        {
            return Err(ColorEffectError::InvalidDeflicker);
        }
        Ok(Self {
            target_luminance,
            strength,
        })
    }

    /// Returns the exposure correction for one measured frame luminance.
    pub fn exposure(self, measured_luminance: f32) -> Result<Exposure, ColorEffectError> {
        if !measured_luminance.is_finite() || measured_luminance <= 0.0 {
            return Err(ColorEffectError::InvalidDeflicker);
        }
        let ratio = self.target_luminance / measured_luminance;
        Exposure::new(ratio.log2() * self.strength)
    }
}

impl Exposure {
    /// Creates an exposure adjustment.
    pub fn new(stops: f32) -> Result<Self, ColorEffectError> {
        if !stops.is_finite() || !(-32.0..=32.0).contains(&stops) {
            return Err(ColorEffectError::InvalidExposure);
        }
        Ok(Self { stops })
    }

    /// Serializes the stable 16-byte uniform payload used by the exposure shader.
    pub fn parameters(self) -> Vec<u8> {
        color_parameters([self.stops, 0.0, 0.0, 0.0])
    }
}

/// Validated brightness and contrast adjustment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrightnessContrast {
    /// Additive brightness adjustment in normalized units.
    pub brightness: f32,
    /// Multiplicative contrast adjustment, where `1.0` is unchanged.
    pub contrast: f32,
}

impl BrightnessContrast {
    /// Creates brightness and contrast parameters.
    pub fn new(brightness: f32, contrast: f32) -> Result<Self, ColorEffectError> {
        if !brightness.is_finite()
            || !contrast.is_finite()
            || !(-1.0..=1.0).contains(&brightness)
            || !(0.0..=8.0).contains(&contrast)
        {
            return Err(ColorEffectError::InvalidBrightnessContrast);
        }
        Ok(Self {
            brightness,
            contrast,
        })
    }

    /// Serializes the stable 16-byte uniform payload used by the brightness/contrast shader.
    pub fn parameters(self) -> Vec<u8> {
        color_parameters([self.brightness, self.contrast, 0.0, 0.0])
    }
}

/// Validated standalone midtone gamma adjustment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gamma {
    /// Correction gamma. Values above `1.0` lift midtones; values below `1.0` darken them.
    pub gamma: f32,
}

impl Default for Gamma {
    fn default() -> Self {
        Self { gamma: 1.0 }
    }
}

impl Gamma {
    /// Creates a gamma adjustment in the supported correction range.
    pub fn new(gamma: f32) -> Result<Self, ColorEffectError> {
        if !gamma.is_finite() || !(0.01..=8.0).contains(&gamma) {
            return Err(ColorEffectError::InvalidGamma);
        }
        Ok(Self { gamma })
    }

    /// Serializes the uniform payload used by the gamma shader.
    pub fn parameters(self) -> Vec<u8> {
        color_parameters([self.gamma, 0.0, 0.0, 0.0])
    }
}

/// White-balance correction expressed as a color temperature and tint offset.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WhiteBalance {
    /// Neutral white-point temperature in Kelvin.
    pub temperature_kelvin: f32,
    /// Green/magenta tint offset in normalized units.
    pub tint: f32,
}

impl Default for WhiteBalance {
    fn default() -> Self {
        Self {
            temperature_kelvin: 6500.0,
            tint: 0.0,
        }
    }
}

impl WhiteBalance {
    /// Creates a white-balance correction for a daylight-relative temperature.
    pub fn new(temperature_kelvin: f32, tint: f32) -> Result<Self, ColorEffectError> {
        if !temperature_kelvin.is_finite()
            || !(2000.0..=12000.0).contains(&temperature_kelvin)
            || !tint.is_finite()
            || !(-1.0..=1.0).contains(&tint)
        {
            return Err(ColorEffectError::InvalidWhiteBalance);
        }
        Ok(Self {
            temperature_kelvin,
            tint,
        })
    }

    /// Serializes the normalized temperature and tint shader payload.
    pub fn parameters(self) -> Vec<u8> {
        color_parameters([self.temperature_factor(), self.tint, 0.0, 0.0])
    }

    fn temperature_factor(self) -> f32 {
        ((self.temperature_kelvin - 6500.0) / 4500.0).clamp(-1.0, 1.0)
    }
}

/// Three-way lift, gamma, and gain color-wheel correction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiftGammaGain {
    /// Shadow offset per channel.
    pub lift: [f32; 3],
    /// Midtone exponent per channel.
    pub gamma: [f32; 3],
    /// Highlight multiplier per channel.
    pub gain: [f32; 3],
}

impl Default for LiftGammaGain {
    fn default() -> Self {
        Self {
            lift: [0.0; 3],
            gamma: [1.0; 3],
            gain: [1.0; 3],
        }
    }
}

impl LiftGammaGain {
    /// Creates a three-way correction with independently editable RGB channels.
    pub fn new(lift: [f32; 3], gamma: [f32; 3], gain: [f32; 3]) -> Result<Self, ColorEffectError> {
        if lift
            .iter()
            .any(|value| !value.is_finite() || !(-1.0..=1.0).contains(value))
            || gamma
                .iter()
                .any(|value| !value.is_finite() || !(0.01..=8.0).contains(value))
            || gain
                .iter()
                .any(|value| !value.is_finite() || !(0.0..=8.0).contains(value))
        {
            return Err(ColorEffectError::InvalidLiftGammaGain);
        }
        Ok(Self { lift, gamma, gain })
    }

    /// Serializes the three aligned `vec4` uniform values used by the shader.
    pub fn parameters(self) -> Vec<u8> {
        color_parameters([
            self.lift[0],
            self.lift[1],
            self.lift[2],
            0.0,
            self.gamma[0],
            self.gamma[1],
            self.gamma[2],
            0.0,
            self.gain[0],
            self.gain[1],
            self.gain[2],
            0.0,
        ])
    }
}

/// Luma-preserving saturation adjustment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Saturation {
    /// Saturation multiplier, where `1.0` is unchanged and `0.0` is monochrome.
    pub amount: f32,
}

impl Default for Saturation {
    fn default() -> Self {
        Self { amount: 1.0 }
    }
}

impl Saturation {
    /// Creates a saturation multiplier.
    pub fn new(amount: f32) -> Result<Self, ColorEffectError> {
        if !amount.is_finite() || !(0.0..=4.0).contains(&amount) {
            return Err(ColorEffectError::InvalidSaturation);
        }
        Ok(Self { amount })
    }

    /// Serializes the uniform payload used by the saturation shader.
    pub fn parameters(self) -> Vec<u8> {
        color_parameters([self.amount, 0.0, 0.0, 0.0])
    }
}

/// Adaptive saturation adjustment that protects already saturated colors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vibrance {
    /// Adaptive adjustment from `-1.0` to `1.0`.
    pub amount: f32,
}

impl Default for Vibrance {
    fn default() -> Self {
        Self { amount: 0.0 }
    }
}

impl Vibrance {
    /// Creates a vibrance adjustment.
    pub fn new(amount: f32) -> Result<Self, ColorEffectError> {
        if !amount.is_finite() || !(-1.0..=1.0).contains(&amount) {
            return Err(ColorEffectError::InvalidVibrance);
        }
        Ok(Self { amount })
    }

    /// Serializes the uniform payload used by the vibrance shader.
    pub fn parameters(self) -> Vec<u8> {
        color_parameters([self.amount, 0.0, 0.0, 0.0])
    }
}

/// Hue rotation in degrees around the neutral axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HueRotate {
    /// Rotation angle in degrees.
    pub degrees: f32,
}

impl Default for HueRotate {
    fn default() -> Self {
        Self { degrees: 0.0 }
    }
}

impl HueRotate {
    /// Creates a hue rotation.
    pub fn new(degrees: f32) -> Result<Self, ColorEffectError> {
        if !degrees.is_finite() || !(-360.0..=360.0).contains(&degrees) {
            return Err(ColorEffectError::InvalidHueRotate);
        }
        Ok(Self { degrees })
    }

    /// Serializes the angle in radians for the hue shader.
    pub fn parameters(self) -> Vec<u8> {
        color_parameters([self.degrees.to_radians(), 0.0, 0.0, 0.0])
    }
}

/// A fused professional color-grade configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorGrade {
    /// Input/output range and master gamma correction.
    pub levels: Levels,
    /// Photographic exposure adjustment.
    pub exposure: Exposure,
    /// Brightness and contrast adjustment.
    pub brightness_contrast: BrightnessContrast,
    /// Standalone midtone gamma adjustment.
    pub gamma: Gamma,
    /// Temperature and tint correction.
    pub white_balance: WhiteBalance,
    /// Three-way color-wheel correction.
    pub lift_gamma_gain: LiftGammaGain,
    /// Luma-preserving saturation.
    pub saturation: Saturation,
    /// Adaptive saturation.
    pub vibrance: Vibrance,
    /// Hue rotation in degrees.
    pub hue_rotate: HueRotate,
}

impl Default for ColorGrade {
    fn default() -> Self {
        Self {
            levels: Levels::default(),
            exposure: Exposure::new(0.0).expect("zero exposure is valid"),
            brightness_contrast: BrightnessContrast::new(0.0, 1.0)
                .expect("identity brightness and contrast are valid"),
            gamma: Gamma::default(),
            white_balance: WhiteBalance::default(),
            lift_gamma_gain: LiftGammaGain::default(),
            saturation: Saturation::default(),
            vibrance: Vibrance::default(),
            hue_rotate: HueRotate::default(),
        }
    }
}

impl ColorGrade {
    /// Creates a builder initialized with identity corrections.
    pub const fn builder() -> ColorGradeBuilder {
        ColorGradeBuilder {
            grade: Self {
                levels: Levels {
                    input_black: 0.0,
                    input_white: 1.0,
                    gamma: 1.0,
                    output_black: 0.0,
                    output_white: 1.0,
                },
                exposure: Exposure { stops: 0.0 },
                brightness_contrast: BrightnessContrast {
                    brightness: 0.0,
                    contrast: 1.0,
                },
                gamma: Gamma { gamma: 1.0 },
                white_balance: WhiteBalance {
                    temperature_kelvin: 6500.0,
                    tint: 0.0,
                },
                lift_gamma_gain: LiftGammaGain {
                    lift: [0.0; 3],
                    gamma: [1.0; 3],
                    gain: [1.0; 3],
                },
                saturation: Saturation { amount: 1.0 },
                vibrance: Vibrance { amount: 0.0 },
                hue_rotate: HueRotate { degrees: 0.0 },
            },
        }
    }

    /// Serializes the stable 128-byte uniform payload used by the fused shader.
    pub fn parameters(self) -> Vec<u8> {
        let levels = self.levels;
        let lift_gamma_gain = self.lift_gamma_gain;
        color_parameters([
            levels.input_black,
            levels.input_white,
            levels.gamma,
            0.0,
            levels.output_black,
            levels.output_white,
            0.0,
            0.0,
            self.exposure.stops,
            self.brightness_contrast.brightness,
            self.brightness_contrast.contrast,
            self.gamma.gamma,
            self.white_balance.temperature_factor(),
            self.white_balance.tint,
            0.0,
            0.0,
            lift_gamma_gain.lift[0],
            lift_gamma_gain.lift[1],
            lift_gamma_gain.lift[2],
            0.0,
            lift_gamma_gain.gamma[0],
            lift_gamma_gain.gamma[1],
            lift_gamma_gain.gamma[2],
            0.0,
            lift_gamma_gain.gain[0],
            lift_gamma_gain.gain[1],
            lift_gamma_gain.gain[2],
            0.0,
            self.saturation.amount,
            self.vibrance.amount,
            self.hue_rotate.degrees.to_radians(),
            0.0,
        ])
    }
}

/// Builder for a fused color-grade configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorGradeBuilder {
    grade: ColorGrade,
}

/// A normalized RGBA8 three-dimensional lookup table.
#[derive(Clone, Debug, PartialEq)]
pub struct Lut3d {
    size: u32,
    data: Vec<u8>,
    domain_min: [f32; 3],
    domain_max: [f32; 3],
}

/// Transfer function used at the boundary of a color operation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TransferFunction {
    /// Values are already linear-light and need no conversion.
    #[default]
    Linear,
    /// IEC 61966-2-1 sRGB electro-optical transfer function.
    Srgb,
    /// SMPTE ST 2084 perceptual quantizer for HDR mastering up to 10,000 nits.
    Pq,
    /// ARIB STD-B67 hybrid log-gamma transfer function.
    Hlg,
}

/// Explicit conversion at an image-processing boundary.
///
/// RGB values are converted through linear light. Input premultiplied RGB is first
/// unpremultiplied, then the transfer function is decoded; the output transfer function is
/// encoded before the requested output premultiplication is applied. Alpha itself is never
/// transfer-function encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorConversion {
    /// Transfer function used by the input RGB channels.
    pub input_transfer: TransferFunction,
    /// Transfer function written to the output RGB channels.
    pub output_transfer: TransferFunction,
    /// Alpha interpretation of the input pixels.
    pub input_alpha: AlphaMode,
    /// Alpha interpretation of the output pixels.
    pub output_alpha: AlphaMode,
}

impl ColorConversion {
    /// Creates an explicit conversion between two RGBA8 representations.
    pub const fn new(
        input_transfer: TransferFunction,
        output_transfer: TransferFunction,
        input_alpha: AlphaMode,
        output_alpha: AlphaMode,
    ) -> Self {
        Self {
            input_transfer,
            output_transfer,
            input_alpha,
            output_alpha,
        }
    }

    /// Serializes the 16-byte uniform payload used by the conversion shader.
    pub fn parameters(self) -> Vec<u8> {
        [
            self.input_transfer.code(),
            self.output_transfer.code(),
            alpha_mode_code(self.input_alpha),
            alpha_mode_code(self.output_alpha),
        ]
        .into_iter()
        .flat_map(u32::to_ne_bytes)
        .collect()
    }

    /// Applies the conversion to a tightly packed RGBA8 image on the host.
    pub fn apply_rgba8(
        self,
        input: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, ColorEffectError> {
        map_rgba8(input, width, height, |pixel| {
            let alpha_value = pixel[3];
            let mut rgb = [pixel[0], pixel[1], pixel[2]];
            if self.input_alpha == AlphaMode::Premultiplied && alpha_value > 0.0 {
                for channel in &mut rgb {
                    *channel /= alpha_value;
                }
            }
            for channel in &mut rgb {
                *channel = self.input_transfer.decode(*channel);
                *channel = self.output_transfer.encode(*channel);
            }
            if self.output_alpha == AlphaMode::Premultiplied {
                for channel in &mut rgb {
                    *channel *= alpha_value;
                }
            }
            [
                (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                (alpha_value * 255.0).round() as u8,
            ]
        })
    }

    /// Adds a conversion pass and preserves semantic image metadata when present.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, GraphError> {
        let input_desc = graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        if input_desc.dimension != ResourceDimension::D2 || input_desc.format != PixelFormat::Rgba8
        {
            return Err(GraphError::UnsupportedTextureFormat { texture: input });
        }
        let output_image = graph.image_desc(input).map(|image| ImageDesc {
            texture: fluxen_core::TextureDesc::rgba8_2d(
                input_desc.extent.width,
                input_desc.extent.height,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ),
            kind: image.kind,
            color: ColorMetadata {
                color_space: match self.output_transfer {
                    TransferFunction::Linear => ColorSpace::Linear,
                    TransferFunction::Srgb => ColorSpace::Srgb,
                    TransferFunction::Pq | TransferFunction::Hlg => ColorSpace::Rec2020,
                },
                alpha_mode: self.output_alpha,
            },
            channels: image.channels.clone(),
        });
        let output = match output_image {
            Some(image) => graph.create_image(image)?,
            None => graph.create_texture(fluxen_core::TextureDesc::rgba8_2d(
                input_desc.extent.width,
                input_desc.extent.height,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ))?,
        };
        let shader = ShaderId::new("motionforge.color.conversion");
        graph.register_wgsl(shader.clone(), COLOR_CONVERSION_WGSL)?;
        graph.add_compute_pass(ComputePass {
            label: "color conversion".into(),
            shader,
            reads: vec![input],
            writes: vec![output],
            workgroups: [
                input_desc.extent.width.div_ceil(16),
                input_desc.extent.height.div_ceil(16),
                1,
            ],
            parameters: self.parameters(),
        })?;
        Ok(output)
    }
}

fn alpha_mode_code(mode: AlphaMode) -> u32 {
    match mode {
        AlphaMode::Opaque => 0,
        AlphaMode::Straight => 1,
        AlphaMode::Premultiplied => 2,
    }
}

impl TransferFunction {
    /// Converts an encoded normalized value to linear light.
    pub fn decode(self, value: f32) -> f32 {
        match self {
            Self::Linear => value,
            Self::Srgb => {
                if value <= 0.04045 {
                    value / 12.92
                } else {
                    ((value + 0.055) / 1.055).powf(2.4)
                }
            }
            Self::Pq => {
                let m1 = 2610.0 / 16384.0;
                let m2 = 2523.0 / 32.0;
                let c1 = 3424.0 / 4096.0;
                let c2 = 2413.0 / 128.0;
                let c3 = 2392.0 / 128.0;
                let value = value.max(0.0).powf(1.0 / m2);
                (((value - c1).max(0.0)) / (c2 - c3 * value))
                    .max(0.0)
                    .powf(1.0 / m1)
            }
            Self::Hlg => {
                let a = 0.17883277;
                let b = 0.28466892;
                let c = 0.559_910_7;
                if value <= 0.5 {
                    (value * value) / 3.0
                } else {
                    (((value - c) / a).exp() + b) / 12.0
                }
            }
        }
    }

    /// Converts a linear-light value to an encoded normalized value.
    pub fn encode(self, value: f32) -> f32 {
        match self {
            Self::Linear => value,
            Self::Srgb => {
                if value <= 0.0031308 {
                    value * 12.92
                } else {
                    1.055 * value.powf(1.0 / 2.4) - 0.055
                }
            }
            Self::Pq => {
                let m1 = 2610.0 / 16384.0;
                let m2 = 2523.0 / 32.0;
                let c1 = 3424.0 / 4096.0;
                let c2 = 2413.0 / 128.0;
                let c3 = 2392.0 / 128.0;
                let value = value.max(0.0).powf(m1);
                ((c1 + c2 * value) / (1.0 + c3 * value)).powf(m2)
            }
            Self::Hlg => {
                let a = 0.17883277;
                let b = 0.28466892;
                let c = 0.559_910_7;
                if value <= 1.0 / 12.0 {
                    (3.0 * value).sqrt()
                } else {
                    a * (12.0 * value - b).ln() + c
                }
            }
        }
    }

    fn code(self) -> u32 {
        match self {
            Self::Linear => 0,
            Self::Srgb => 1,
            Self::Pq => 2,
            Self::Hlg => 3,
        }
    }
}

impl Lut3d {
    /// Creates an identity LUT of the requested cubic size.
    pub fn identity(size: u32) -> Result<Self, ColorEffectError> {
        validate_lut_size(size)?;
        let mut data = Vec::with_capacity(size as usize * size as usize * size as usize * 4);
        for red in 0..size {
            for green in 0..size {
                for blue in 0..size {
                    data.extend_from_slice(&[
                        scale_lut_coordinate(red, size),
                        scale_lut_coordinate(green, size),
                        scale_lut_coordinate(blue, size),
                        255,
                    ]);
                }
            }
        }
        Ok(Self {
            size,
            data,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
        })
    }

    /// Parses a normalized `.cube` 3D LUT.
    pub fn from_cube_str(source: &str) -> Result<Self, ColorEffectError> {
        let mut size = None;
        let mut values = Vec::new();
        let mut domain_min = [0.0; 3];
        let mut domain_max = [1.0; 3];
        for line in source.lines() {
            let line = line.split('#').next().unwrap_or_default().trim();
            if line.is_empty() {
                continue;
            }
            let mut tokens = line.split_whitespace();
            match tokens.next() {
                Some("TITLE") => continue,
                Some(keyword @ ("DOMAIN_MIN" | "DOMAIN_MAX")) => {
                    let domain = line
                        .split_whitespace()
                        .skip(1)
                        .map(|value| value.parse::<f32>())
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|_| ColorEffectError::InvalidLut)?;
                    if domain.len() != 3 || domain.iter().any(|value| !value.is_finite()) {
                        return Err(ColorEffectError::InvalidLut);
                    }
                    if keyword == "DOMAIN_MIN" {
                        domain_min.copy_from_slice(&domain);
                    } else {
                        domain_max.copy_from_slice(&domain);
                    }
                }
                Some("LUT_3D_SIZE") => {
                    size = tokens.next().and_then(|value| value.parse::<u32>().ok());
                }
                Some(_) => {
                    let channels = line
                        .split_whitespace()
                        .map(|value| value.parse::<f32>())
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|_| ColorEffectError::InvalidLut)?;
                    if channels.len() != 3
                        || channels
                            .iter()
                            .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
                    {
                        return Err(ColorEffectError::InvalidLut);
                    }
                    values.extend_from_slice(&[
                        (channels[0] * 255.0).round() as u8,
                        (channels[1] * 255.0).round() as u8,
                        (channels[2] * 255.0).round() as u8,
                        255,
                    ]);
                }
                None => {}
            }
        }
        let size = size.ok_or(ColorEffectError::InvalidLut)?;
        validate_lut_size(size)?;
        let expected = size as usize * size as usize * size as usize * 4;
        if values.len() != expected {
            return Err(ColorEffectError::InvalidLut);
        }
        if domain_min
            .iter()
            .zip(domain_max.iter())
            .any(|(minimum, maximum)| maximum <= minimum)
        {
            return Err(ColorEffectError::InvalidLut);
        }
        Ok(Self {
            size,
            data: values,
            domain_min,
            domain_max,
        })
    }

    /// Returns the cubic LUT dimension.
    pub const fn size(&self) -> u32 {
        self.size
    }

    /// Returns tightly packed RGBA8 data in `.cube` red-major order.
    pub fn rgba8_data(&self) -> &[u8] {
        &self.data
    }

    /// Returns the input domain declared by the `.cube` file.
    pub fn domain(&self) -> ([f32; 3], [f32; 3]) {
        (self.domain_min, self.domain_max)
    }

    /// Returns the stable uniform payload consumed by the LUT shader.
    pub fn parameters(&self) -> Vec<u8> {
        self.parameters_with_transfer(TransferFunction::Linear, TransferFunction::Linear)
    }

    /// Returns the LUT shader parameters with explicit input and output transfer functions.
    pub fn parameters_with_transfer(
        &self,
        input: TransferFunction,
        output: TransferFunction,
    ) -> Vec<u8> {
        let mut parameters = Vec::with_capacity(48);
        parameters.extend_from_slice(
            &[self.size, input.code(), output.code(), 0]
                .into_iter()
                .flat_map(u32::to_ne_bytes)
                .collect::<Vec<_>>(),
        );
        parameters.extend(
            [
                self.domain_min[0],
                self.domain_min[1],
                self.domain_min[2],
                0.0,
            ]
            .into_iter()
            .flat_map(f32::to_ne_bytes),
        );
        parameters.extend(
            [
                self.domain_max[0],
                self.domain_max[1],
                self.domain_max[2],
                0.0,
            ]
            .into_iter()
            .flat_map(f32::to_ne_bytes),
        );
        parameters
    }

    /// Applies the LUT with trilinear interpolation to a packed RGBA8 image.
    pub fn apply_rgba8(
        &self,
        input: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, ColorEffectError> {
        map_rgb_rgba8(input, width, height, |rgb| self.sample(rgb))
    }

    /// Applies the LUT with explicit transfer-function conversion around the lookup.
    pub fn apply_rgba8_with_transfer(
        &self,
        input: &[u8],
        width: u32,
        height: u32,
        input_transfer: TransferFunction,
        output_transfer: TransferFunction,
    ) -> Result<Vec<u8>, ColorEffectError> {
        map_rgb_rgba8(input, width, height, |rgb| {
            let linear = rgb.map(|value| input_transfer.decode(value));
            self.sample(linear)
                .map(|value| output_transfer.encode(value))
        })
    }

    fn sample(&self, rgb: [f32; 3]) -> [f32; 3] {
        let scale = self.size as f32 - 1.0;
        let normalized: [f32; 3] = std::array::from_fn(|channel| {
            ((rgb[channel] - self.domain_min[channel])
                / (self.domain_max[channel] - self.domain_min[channel]))
                .clamp(0.0, 1.0)
        });
        let position = [
            normalized[2] * scale,
            normalized[1] * scale,
            normalized[0] * scale,
        ];
        let base = position.map(|value| value.floor() as u32);
        let next = base.map(|value| (value + 1).min(self.size - 1));
        let weight = position.map(|value| value.fract());
        let mut result = [0.0; 3];
        for z in 0..2 {
            for y in 0..2 {
                for x in 0..2 {
                    let coordinates = [
                        if x == 0 { base[0] } else { next[0] },
                        if y == 0 { base[1] } else { next[1] },
                        if z == 0 { base[2] } else { next[2] },
                    ];
                    let interpolation = if x == 0 { 1.0 - weight[0] } else { weight[0] }
                        * if y == 0 { 1.0 - weight[1] } else { weight[1] }
                        * if z == 0 { 1.0 - weight[2] } else { weight[2] };
                    let texel = self.texel(coordinates);
                    for channel in 0..3 {
                        result[channel] += texel[channel] * interpolation;
                    }
                }
            }
        }
        result
    }

    fn texel(&self, coordinates: [u32; 3]) -> [f32; 3] {
        let index = ((coordinates[2] * self.size + coordinates[1]) * self.size + coordinates[0])
            as usize
            * 4;
        [
            self.data[index] as f32 / 255.0,
            self.data[index + 1] as f32 / 255.0,
            self.data[index + 2] as f32 / 255.0,
        ]
    }
}

fn validate_lut_size(size: u32) -> Result<(), ColorEffectError> {
    if !(2..=64).contains(&size) {
        return Err(ColorEffectError::InvalidLut);
    }
    Ok(())
}

fn scale_lut_coordinate(value: u32, size: u32) -> u8 {
    (value * 255 / (size - 1)) as u8
}

impl ColorGradeBuilder {
    /// Replaces the levels correction.
    pub const fn levels(mut self, value: Levels) -> Self {
        self.grade.levels = value;
        self
    }

    /// Replaces the exposure correction.
    pub const fn exposure(mut self, value: Exposure) -> Self {
        self.grade.exposure = value;
        self
    }

    /// Replaces the brightness and contrast correction.
    pub const fn brightness_contrast(mut self, value: BrightnessContrast) -> Self {
        self.grade.brightness_contrast = value;
        self
    }

    /// Replaces the standalone gamma correction.
    pub const fn gamma(mut self, value: Gamma) -> Self {
        self.grade.gamma = value;
        self
    }

    /// Replaces the white-balance correction.
    pub const fn white_balance(mut self, value: WhiteBalance) -> Self {
        self.grade.white_balance = value;
        self
    }

    /// Replaces the three-way lift/gamma/gain correction.
    pub const fn lift_gamma_gain(mut self, value: LiftGammaGain) -> Self {
        self.grade.lift_gamma_gain = value;
        self
    }

    /// Replaces the saturation correction.
    pub const fn saturation(mut self, value: Saturation) -> Self {
        self.grade.saturation = value;
        self
    }

    /// Replaces the vibrance correction.
    pub const fn vibrance(mut self, value: Vibrance) -> Self {
        self.grade.vibrance = value;
        self
    }

    /// Replaces the hue rotation correction.
    pub const fn hue_rotate(mut self, value: HueRotate) -> Self {
        self.grade.hue_rotate = value;
        self
    }

    /// Finishes the identity-based color-grade configuration.
    pub const fn build(self) -> ColorGrade {
        self.grade
    }
}

fn color_parameters(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values.into_iter().flat_map(f32::to_ne_bytes).collect()
}

/// Applies levels to a packed RGBA8 image on the host.
pub fn levels_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: Levels,
) -> Result<Vec<u8>, ColorEffectError> {
    map_color_rgba8(input, width, height, |value| {
        let normalized = ((value - config.input_black) / (config.input_white - config.input_black))
            .clamp(0.0, 1.0)
            .powf(1.0 / config.gamma);
        config.output_black + normalized * (config.output_white - config.output_black)
    })
}

/// Applies exposure to a packed RGBA8 image on the host.
pub fn exposure_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: Exposure,
) -> Result<Vec<u8>, ColorEffectError> {
    let multiplier = 2.0_f32.powf(config.stops);
    map_color_rgba8(input, width, height, |value| value * multiplier)
}

/// Applies brightness and contrast to a packed RGBA8 image on the host.
pub fn brightness_contrast_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: BrightnessContrast,
) -> Result<Vec<u8>, ColorEffectError> {
    map_color_rgba8(input, width, height, |value| {
        (value - 0.5) * config.contrast + 0.5 + config.brightness
    })
}

/// Applies standalone gamma to a packed RGBA8 image on the host.
pub fn gamma_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: Gamma,
) -> Result<Vec<u8>, ColorEffectError> {
    map_color_rgba8(input, width, height, |value| value.powf(1.0 / config.gamma))
}

/// Applies white balance to a packed RGBA8 image on the host.
pub fn white_balance_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: WhiteBalance,
) -> Result<Vec<u8>, ColorEffectError> {
    let factor = config.temperature_factor();
    map_rgb_rgba8(input, width, height, |rgb| {
        let tint = config.tint;
        [
            rgb[0] * (1.0 + factor * 0.25 - tint * 0.1),
            rgb[1] * (1.0 + tint * 0.1),
            rgb[2] * (1.0 - factor * 0.25 - tint * 0.1),
        ]
    })
}

/// Applies lift, gamma, and gain to a packed RGBA8 image on the host.
pub fn lift_gamma_gain_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: LiftGammaGain,
) -> Result<Vec<u8>, ColorEffectError> {
    map_rgb_rgba8(input, width, height, |rgb| {
        std::array::from_fn(|index| {
            ((rgb[index] + config.lift[index]).max(0.0) * config.gain[index])
                .powf(1.0 / config.gamma[index])
        })
    })
}

/// Applies saturation to a packed RGBA8 image on the host.
pub fn saturation_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: Saturation,
) -> Result<Vec<u8>, ColorEffectError> {
    map_rgb_rgba8(input, width, height, |rgb| {
        let luma = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
        std::array::from_fn(|index| luma + (rgb[index] - luma) * config.amount)
    })
}

/// Applies adaptive saturation to a packed RGBA8 image on the host.
pub fn vibrance_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: Vibrance,
) -> Result<Vec<u8>, ColorEffectError> {
    map_rgb_rgba8(input, width, height, |rgb| {
        let luma = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
        let saturation = rgb[0].max(rgb[1]).max(rgb[2]) - rgb[0].min(rgb[1]).min(rgb[2]);
        let factor = 1.0 + config.amount * (1.0 - saturation);
        std::array::from_fn(|index| luma + (rgb[index] - luma) * factor)
    })
}

/// Applies hue rotation to a packed RGBA8 image on the host.
pub fn hue_rotate_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: HueRotate,
) -> Result<Vec<u8>, ColorEffectError> {
    let angle = config.degrees.to_radians();
    let sine = angle.sin();
    let cosine = angle.cos();
    map_rgb_rgba8(input, width, height, |rgb| {
        let luma = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
        [
            luma + (rgb[0] - luma) * cosine + (rgb[1] - rgb[2]) * sine * 0.25,
            luma + (rgb[1] - luma) * cosine + (rgb[2] - rgb[0]) * sine * 0.25,
            luma + (rgb[2] - luma) * cosine + (rgb[0] - rgb[1]) * sine * 0.25,
        ]
    })
}

/// Applies the complete fused color grade to a packed RGBA8 image on the host.
pub fn color_grade_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: ColorGrade,
) -> Result<Vec<u8>, ColorEffectError> {
    map_rgb_rgba8(input, width, height, |mut rgb| {
        let levels = config.levels;
        rgb = rgb.map(|value| {
            let normalized = ((value - levels.input_black)
                / (levels.input_white - levels.input_black))
                .clamp(0.0, 1.0)
                .powf(1.0 / levels.gamma);
            levels.output_black + normalized * (levels.output_white - levels.output_black)
        });
        let exposure = 2.0_f32.powf(config.exposure.stops);
        rgb = rgb.map(|value| {
            (value * exposure - 0.5) * config.brightness_contrast.contrast
                + 0.5
                + config.brightness_contrast.brightness
        });
        rgb = rgb.map(|value| value.max(0.0).powf(1.0 / config.gamma.gamma));
        let temperature = config.white_balance.temperature_factor();
        let tint = config.white_balance.tint;
        rgb = [
            rgb[0] * (1.0 + temperature * 0.25 - tint * 0.1),
            rgb[1] * (1.0 + tint * 0.1),
            rgb[2] * (1.0 - temperature * 0.25 - tint * 0.1),
        ];
        let lift_gamma_gain = config.lift_gamma_gain;
        rgb = std::array::from_fn(|index| {
            ((rgb[index] + lift_gamma_gain.lift[index]).max(0.0) * lift_gamma_gain.gain[index])
                .powf(1.0 / lift_gamma_gain.gamma[index])
        });
        let luma = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
        rgb = rgb.map(|value| luma + (value - luma) * config.saturation.amount);
        let saturation = rgb[0].max(rgb[1]).max(rgb[2]) - rgb[0].min(rgb[1]).min(rgb[2]);
        let factor = 1.0 + config.vibrance.amount * (1.0 - saturation);
        rgb = rgb.map(|value| luma + (value - luma) * factor);
        let angle = config.hue_rotate.degrees.to_radians();
        let sine = angle.sin();
        let cosine = angle.cos();
        [
            luma + (rgb[0] - luma) * cosine + (rgb[1] - rgb[2]) * sine * 0.25,
            luma + (rgb[1] - luma) * cosine + (rgb[2] - rgb[0]) * sine * 0.25,
            luma + (rgb[2] - luma) * cosine + (rgb[0] - rgb[1]) * sine * 0.25,
        ]
    })
}

/// Applies a fused color grade followed by a normalized 3D LUT on the host.
pub fn color_grade_with_lut_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: ColorGrade,
    lut: &Lut3d,
) -> Result<Vec<u8>, ColorEffectError> {
    let graded = color_grade_rgba8(input, width, height, config)?;
    lut.apply_rgba8(&graded, width, height)
}

fn map_color_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    transform: impl Fn(f32) -> f32,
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
    let mut output = input.to_vec();
    for pixel in output.as_chunks_mut::<4>().0 {
        for channel in &mut pixel[..3] {
            *channel = (transform(*channel as f32 / 255.0).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    Ok(output)
}

fn map_rgb_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    transform: impl Fn([f32; 3]) -> [f32; 3],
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
    let mut output = input.to_vec();
    for pixel in output.as_chunks_mut::<4>().0 {
        let rgb = [
            pixel[0] as f32 / 255.0,
            pixel[1] as f32 / 255.0,
            pixel[2] as f32 / 255.0,
        ];
        for (channel, value) in transform(rgb).into_iter().enumerate() {
            pixel[channel] = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    Ok(output)
}

fn map_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    transform: impl Fn([f32; 4]) -> [u8; 4],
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
    let mut output = Vec::with_capacity(input.len());
    for pixel in input.as_chunks::<4>().0 {
        output.extend_from_slice(&transform([
            pixel[0] as f32 / 255.0,
            pixel[1] as f32 / 255.0,
            pixel[2] as f32 / 255.0,
            pixel[3] as f32 / 255.0,
        ]));
    }
    Ok(output)
}

/// Failures when converting straight linear sRGB samples to preview bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearDisplayError {
    /// A non-finite component occurred at this zero-based pixel index.
    NonFinitePixel {
        /// Position in the input slice.
        index: usize,
    },
    /// The packed output exceeds the host allocation limit.
    ImageTooLarge,
}

impl std::fmt::Display for LinearDisplayError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonFinitePixel { index } => write!(f, "Non-finite linear RGBA pixel {index}"),
            Self::ImageTooLarge => f.write_str("Linear display output exceeds host limits"),
        }
    }
}

impl std::error::Error for LinearDisplayError {}

/// Convert straight scene-linear sRGB samples into packed straight RGBA8.
///
/// Clip each RGB component to [0, 1] before encoding with
/// [TransferFunction::Srgb]. Clip alpha independently without a transfer
/// function. Quantize each component using f32 multiplication by 255 and
/// nearest rounding, with half steps rounded up. Preserve hidden RGB and
/// input order. An empty input produces an empty buffer. No tone mapping,
/// premultiplication, exposure adjustment or gamut conversion is applied.
///
/// # Errors
///
/// Reject non-finite samples or an unrepresentable output allocation
/// without returning partial output.
pub fn linear_srgb_to_rgba8(input: &[[f32; 4]]) -> Result<Vec<u8>, LinearDisplayError> {
    let len = input
        .len()
        .checked_mul(4)
        .ok_or(LinearDisplayError::ImageTooLarge)?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(len)
        .map_err(|_| LinearDisplayError::ImageTooLarge)?;
    let quantize = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    let encode = |v: f32| quantize(TransferFunction::Srgb.encode(v.clamp(0.0, 1.0)));
    for (index, &[r, g, b, a]) in input.iter().enumerate() {
        if ![r, g, b, a].into_iter().all(f32::is_finite) {
            return Err(LinearDisplayError::NonFinitePixel { index });
        }
        output.extend_from_slice(&[encode(r), encode(g), encode(b), quantize(a)]);
    }
    Ok(output)
}

/// Errors returned by the color adjustment reference implementations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorEffectError {
    /// The image dimensions exceed host allocation limits.
    ImageTooLarge,
    /// The input slice does not match the declared RGBA8 dimensions.
    InputLength {
        /// Required input length in bytes.
        expected: usize,
        /// Actual input length in bytes.
        actual: usize,
    },
    /// Levels parameters are outside normalized ranges or have an invalid ordering.
    InvalidLevels,
    /// Exposure is not finite or exceeds the supported stop range.
    InvalidExposure,
    /// Deflicker target, strength, or measured luminance is invalid.
    InvalidDeflicker,
    /// Brightness or contrast is outside the supported range.
    InvalidBrightnessContrast,
    /// Gamma is not finite or outside the supported range.
    InvalidGamma,
    /// White-balance temperature or tint is outside the supported range.
    InvalidWhiteBalance,
    /// Lift, gamma, or gain is outside the supported range.
    InvalidLiftGammaGain,
    /// Saturation is outside the supported range.
    InvalidSaturation,
    /// Vibrance is outside the supported range.
    InvalidVibrance,
    /// Hue rotation is not finite or exceeds one full turn in either direction.
    InvalidHueRotate,
    /// A 3D LUT is malformed or outside the supported normalized format.
    InvalidLut,
    /// Tone-curve control points are outside normalized monotonic ranges.
    InvalidCurves,
    /// Sharpening amount is outside the supported range.
    InvalidSharpen,
}

impl std::fmt::Display for ColorEffectError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ImageTooLarge => formatter.write_str("image dimensions exceed host limits"),
            Self::InputLength { expected, actual } => {
                write!(
                    formatter,
                    "expected {expected} RGBA8 bytes, received {actual}"
                )
            }
            Self::InvalidLevels => formatter.write_str("levels parameters are invalid"),
            Self::InvalidExposure => formatter.write_str("exposure stops are invalid"),
            Self::InvalidDeflicker => formatter.write_str("deflicker parameters are invalid"),
            Self::InvalidBrightnessContrast => {
                formatter.write_str("brightness or contrast parameters are invalid")
            }
            Self::InvalidGamma => formatter.write_str("gamma is invalid"),
            Self::InvalidWhiteBalance => {
                formatter.write_str("white-balance parameters are invalid")
            }
            Self::InvalidLiftGammaGain => {
                formatter.write_str("lift, gamma, or gain parameters are invalid")
            }
            Self::InvalidSaturation => formatter.write_str("saturation is invalid"),
            Self::InvalidVibrance => formatter.write_str("vibrance is invalid"),
            Self::InvalidHueRotate => formatter.write_str("hue rotation is invalid"),
            Self::InvalidLut => formatter.write_str("3D LUT data is invalid"),
            Self::InvalidCurves => formatter.write_str("tone-curve control points are invalid"),
            Self::InvalidSharpen => formatter.write_str("sharpen amount is invalid"),
        }
    }
}

impl std::error::Error for ColorEffectError {}
