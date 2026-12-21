use super::*;

/// Controls how a Blend node maps its alpha matte into the output extent.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(u32)]
pub enum BlendMaskFit {
    /// Keep one-to-one pixel scale and center the matte.
    #[default]
    Native = 0,
    /// Preserve aspect ratio and fit the entire matte inside the output.
    Contain = 1,
    /// Preserve aspect ratio and fill the output, cropping the matte at the edges.
    Cover = 2,
    /// Scale each axis independently to fill the output.
    Stretch = 3,
}

/// Photoshop-style layer compositing modes supported by the first blend slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlendMode {
    /// Replace the background with the foreground using opacity and alpha compositing.
    Normal,
    /// Deterministically dissolves foreground coverage using the pixel coordinate hash.
    Dissolve,
    /// Paints only into transparent background regions.
    Behind,
    /// Clears the covered output region.
    Clear,
    /// Add foreground and background channel values.
    Add,
    /// Multiply foreground and background channel values.
    Multiply,
    /// Invert, multiply, and invert again to lighten the result.
    Screen,
    /// Choose the darker channel value.
    Darken,
    /// Choose the lighter channel value.
    Lighten,
    /// Increase contrast by burning the background toward the foreground color.
    ColorBurn,
    /// Decrease brightness by subtracting the foreground.
    LinearBurn,
    /// Choose the whole color with the lower channel sum.
    DarkerColor,
    /// Increase brightness by dodging the background toward the foreground color.
    ColorDodge,
    /// Add foreground and background channel values.
    LinearDodge,
    /// Choose the whole color with the higher channel sum.
    LighterColor,
    /// Multiply dark values and screen light values.
    Overlay,
    /// Apply a soft spotlight contrast curve.
    SoftLight,
    /// Apply a hard spotlight contrast curve.
    HardLight,
    /// Apply burn or dodge depending on foreground luminance.
    VividLight,
    /// Add or subtract contrast around 50% gray.
    LinearLight,
    /// Select the darker or lighter of two thresholded colors.
    PinLight,
    /// Quantize vivid-light output to black or white.
    HardMix,
    /// Subtract the darker channel from the lighter channel.
    Difference,
    /// Difference with reduced contrast.
    Exclusion,
    /// Subtract foreground from background.
    Subtract,
    /// Divide background by foreground.
    Divide,
    /// Preserve base saturation and luminance while taking foreground hue.
    Hue,
    /// Preserve base hue and luminance while taking foreground saturation.
    Saturation,
    /// Preserve base luminance while taking foreground hue and saturation.
    Color,
    /// Preserve base hue and saturation while taking foreground luminance.
    Luminosity,
    /// Group behavior that lets child layers pass through without group compositing.
    PassThrough,
}

impl BlendMode {
    const fn shader_value(self) -> u32 {
        match self {
            Self::Normal => 0,
            Self::Dissolve => 1,
            Self::Behind => 2,
            Self::Clear => 3,
            Self::Add => 4,
            Self::Multiply => 5,
            Self::Screen => 6,
            Self::Darken => 7,
            Self::Lighten => 8,
            Self::ColorBurn => 9,
            Self::LinearBurn => 10,
            Self::DarkerColor => 11,
            Self::ColorDodge => 12,
            Self::LinearDodge => 13,
            Self::LighterColor => 14,
            Self::Overlay => 15,
            Self::SoftLight => 16,
            Self::HardLight => 17,
            Self::VividLight => 18,
            Self::LinearLight => 19,
            Self::PinLight => 20,
            Self::HardMix => 21,
            Self::Difference => 22,
            Self::Exclusion => 23,
            Self::Subtract => 24,
            Self::Divide => 25,
            Self::Hue => 26,
            Self::Saturation => 27,
            Self::Color => 28,
            Self::Luminosity => 29,
            Self::PassThrough => 30,
        }
    }
}

/// Configuration for a two-input layer composite.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Blend {
    /// Channel compositing equation.
    pub mode: BlendMode,
    /// Foreground contribution in the inclusive range `[0, 1]`.
    pub opacity: f32,
}

impl Blend {
    /// Creates a blend configuration after validating opacity.
    pub fn new(mode: BlendMode, opacity: f32) -> Result<Self, BlendError> {
        if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
            return Err(BlendError::InvalidOpacity);
        }
        Ok(Self { mode, opacity })
    }

    /// Serializes the mode and opacity for the portable blend shader.
    pub fn parameters(self) -> Vec<u8> {
        self.parameters_with_mask(None)
    }

    /// Serializes Blend settings and an optional GPU-sampled alpha matte transform.
    pub fn parameters_with_mask(self, mask: Option<(BlendMaskFit, [i32; 2])>) -> Vec<u8> {
        let (fit, offset) = mask.unwrap_or((BlendMaskFit::Native, [0, 0]));
        let mask_enabled = u32::from(mask.is_some());
        [
            self.mode.shader_value().to_ne_bytes().as_slice(),
            self.opacity.to_ne_bytes().as_slice(),
            mask_enabled.to_ne_bytes().as_slice(),
            (fit as u32).to_ne_bytes().as_slice(),
            offset[0].to_ne_bytes().as_slice(),
            offset[1].to_ne_bytes().as_slice(),
            [0_u8; 8].as_slice(),
        ]
        .concat()
    }

    /// Adds one two-input blend pass to a neutral render graph.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        background: TextureId,
        foreground: TextureId,
    ) -> Result<TextureId, GraphError> {
        let background_desc = graph
            .texture_desc(background)
            .ok_or(GraphError::UnknownTexture {
                texture: background,
            })?;
        let foreground_desc = graph
            .texture_desc(foreground)
            .ok_or(GraphError::UnknownTexture {
                texture: foreground,
            })?;
        if background_desc.dimension != ResourceDimension::D2
            || background_desc.format != PixelFormat::Rgba8
            || foreground_desc.dimension != background_desc.dimension
            || foreground_desc.format != background_desc.format
            || foreground_desc.extent != background_desc.extent
        {
            return Err(GraphError::UnsupportedTextureFormat {
                texture: foreground,
            });
        }
        let output = graph.create_texture(TextureDesc {
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ..background_desc
        })?;
        graph.register_wgsl(ShaderId::new("motionforge.blend"), BLEND_WGSL)?;
        graph.add_compute_pass(ComputePass {
            label: "layer blend".into(),
            shader: ShaderId::new("motionforge.blend"),
            reads: vec![background, foreground, foreground],
            writes: vec![output],
            workgroups: [
                background_desc.extent.width.div_ceil(16),
                background_desc.extent.height.div_ceil(16),
                1,
            ],
            parameters: self.parameters(),
        })?;
        Ok(output)
    }
}

/// Errors returned by blend configuration and host reference execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlendError {
    /// Opacity is non-finite or outside `[0, 1]`.
    InvalidOpacity,
    /// Image dimensions overflowed the host allocation calculation.
    ImageTooLarge,
    /// An input does not match the declared RGBA8 dimensions.
    InputLength {
        /// Required input length in bytes.
        expected: usize,
        /// Actual input length in bytes.
        actual: usize,
    },
}

impl std::fmt::Display for BlendError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidOpacity => {
                formatter.write_str("blend opacity must be finite and in [0, 1]")
            }
            Self::ImageTooLarge => formatter.write_str("image dimensions exceed host limits"),
            Self::InputLength { expected, actual } => {
                write!(
                    formatter,
                    "expected {expected} RGBA8 bytes, received {actual}"
                )
            }
        }
    }
}

impl std::error::Error for BlendError {}

/// Applies a blend mode to tightly packed straight-alpha RGBA8 images.
pub fn blend_rgba8(
    background: &[u8],
    foreground: &[u8],
    width: u32,
    height: u32,
    config: Blend,
) -> Result<Vec<u8>, BlendError> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(BlendError::ImageTooLarge)?;
    for input in [background, foreground] {
        if input.len() != expected {
            return Err(BlendError::InputLength {
                expected,
                actual: input.len(),
            });
        }
    }
    if !config.opacity.is_finite() || !(0.0..=1.0).contains(&config.opacity) {
        return Err(BlendError::InvalidOpacity);
    }
    let mut output = Vec::with_capacity(expected);
    let (background_pixels, _) = background.as_chunks::<4>();
    let (foreground_pixels, _) = foreground.as_chunks::<4>();
    for (index, (background, foreground)) in background_pixels
        .iter()
        .zip(foreground_pixels.iter())
        .enumerate()
    {
        let background_alpha = background[3] as f32 / 255.0;
        let source_alpha = foreground[3] as f32 / 255.0;
        let mut foreground_alpha = source_alpha * config.opacity;
        if config.mode == BlendMode::Dissolve {
            let x = (index as u32) % width;
            let y = (index as u32) / width;
            foreground_alpha = if dissolve_keeps_pixel(x, y, source_alpha * config.opacity) {
                source_alpha
            } else {
                0.0
            };
        }
        if config.mode == BlendMode::Behind {
            foreground_alpha *= 1.0 - background_alpha;
        }
        if config.mode == BlendMode::Clear {
            output.extend_from_slice(&[
                background[0],
                background[1],
                background[2],
                (background_alpha * (1.0 - foreground_alpha) * 255.0)
                    .round()
                    .clamp(0.0, 255.0) as u8,
            ]);
            continue;
        }
        let output_alpha = foreground_alpha + background_alpha * (1.0 - foreground_alpha);
        let background_rgb = [
            background[0] as f32 / 255.0,
            background[1] as f32 / 255.0,
            background[2] as f32 / 255.0,
        ];
        let foreground_rgb = [
            foreground[0] as f32 / 255.0,
            foreground[1] as f32 / 255.0,
            foreground[2] as f32 / 255.0,
        ];
        let blended = blend_rgb(config.mode, background_rgb, foreground_rgb);
        for channel in 0..3 {
            let premultiplied = blended[channel] * foreground_alpha * background_alpha
                + foreground_rgb[channel] * foreground_alpha * (1.0 - background_alpha)
                + background_rgb[channel] * background_alpha * (1.0 - foreground_alpha);
            output.push(if output_alpha > 0.0 {
                (premultiplied / output_alpha * 255.0)
                    .round()
                    .clamp(0.0, 255.0) as u8
            } else {
                0
            });
        }
        output.push((output_alpha * 255.0).round().clamp(0.0, 255.0) as u8);
    }
    Ok(output)
}

fn dissolve_keeps_pixel(x: u32, y: u32, probability: f32) -> bool {
    let mut hash = x
        .wrapping_mul(1_664_525)
        .wrapping_add(y.wrapping_mul(1_013_904_223))
        .wrapping_add(374_761_393);
    hash = (hash ^ (hash >> 16)).wrapping_mul(2_246_822_519);
    hash ^= hash >> 13;
    (hash & 65_535) as f32 / 65_536.0 < probability
}

fn blend_rgb(mode: BlendMode, background: [f32; 3], foreground: [f32; 3]) -> [f32; 3] {
    if matches!(mode, BlendMode::DarkerColor | BlendMode::LighterColor) {
        let background_sum = background.iter().sum::<f32>();
        let foreground_sum = foreground.iter().sum::<f32>();
        return if (mode == BlendMode::DarkerColor && background_sum <= foreground_sum)
            || (mode == BlendMode::LighterColor && background_sum >= foreground_sum)
        {
            background
        } else {
            foreground
        };
    }
    if matches!(
        mode,
        BlendMode::Hue | BlendMode::Saturation | BlendMode::Color | BlendMode::Luminosity
    ) {
        return blend_hsl(mode, background, foreground);
    }
    [
        blend_channel(mode, background[0], foreground[0]),
        blend_channel(mode, background[1], foreground[1]),
        blend_channel(mode, background[2], foreground[2]),
    ]
}

fn blend_channel(mode: BlendMode, background: f32, foreground: f32) -> f32 {
    match mode {
        BlendMode::Normal => foreground,
        BlendMode::Dissolve | BlendMode::Behind | BlendMode::Clear | BlendMode::PassThrough => {
            foreground
        }
        BlendMode::Add | BlendMode::LinearDodge => (background + foreground).min(1.0),
        BlendMode::Multiply => background * foreground,
        BlendMode::Screen => 1.0 - (1.0 - background) * (1.0 - foreground),
        BlendMode::Darken => background.min(foreground),
        BlendMode::Lighten => background.max(foreground),
        BlendMode::ColorBurn => {
            if foreground == 0.0 {
                0.0
            } else {
                (1.0 - (1.0 - background) / foreground).max(0.0)
            }
        }
        BlendMode::LinearBurn => (background + foreground - 1.0).max(0.0),
        BlendMode::ColorDodge => {
            if foreground >= 1.0 {
                1.0
            } else {
                (background / (1.0 - foreground)).min(1.0)
            }
        }
        BlendMode::Overlay => {
            if background <= 0.5 {
                2.0 * background * foreground
            } else {
                1.0 - 2.0 * (1.0 - background) * (1.0 - foreground)
            }
        }
        BlendMode::SoftLight => {
            if foreground <= 0.5 {
                background - (1.0 - 2.0 * foreground) * background * (1.0 - background)
            } else {
                let curve = if background <= 0.25 {
                    ((16.0 * background - 12.0) * background + 4.0) * background
                } else {
                    background.sqrt()
                };
                background + (2.0 * foreground - 1.0) * (curve - background)
            }
        }
        BlendMode::HardLight => blend_channel(BlendMode::Overlay, foreground, background),
        BlendMode::VividLight => {
            if foreground <= 0.5 {
                blend_channel(BlendMode::ColorBurn, background, foreground * 2.0)
            } else {
                blend_channel(BlendMode::ColorDodge, background, foreground * 2.0 - 1.0)
            }
        }
        BlendMode::LinearLight => (background + 2.0 * foreground - 1.0).clamp(0.0, 1.0),
        BlendMode::PinLight => {
            if foreground <= 0.5 {
                background.min(2.0 * foreground)
            } else {
                background.max(2.0 * foreground - 1.0)
            }
        }
        BlendMode::HardMix => {
            if blend_channel(BlendMode::VividLight, background, foreground) < 0.5 {
                0.0
            } else {
                1.0
            }
        }
        BlendMode::Difference => (background - foreground).abs(),
        BlendMode::Exclusion => background + foreground - 2.0 * background * foreground,
        BlendMode::Subtract => (background - foreground).max(0.0),
        BlendMode::Divide => {
            if foreground == 0.0 {
                1.0
            } else {
                (background / foreground).min(1.0)
            }
        }
        BlendMode::Hue
        | BlendMode::Saturation
        | BlendMode::Color
        | BlendMode::Luminosity
        | BlendMode::DarkerColor
        | BlendMode::LighterColor => unreachable!(),
    }
}

fn blend_hsl(mode: BlendMode, background: [f32; 3], foreground: [f32; 3]) -> [f32; 3] {
    let (background_hue, background_saturation, background_luminance) = rgb_to_hsl(background);
    let (foreground_hue, foreground_saturation, foreground_luminance) = rgb_to_hsl(foreground);
    match mode {
        BlendMode::Hue => hsl_to_rgb((foreground_hue, background_saturation, background_luminance)),
        BlendMode::Saturation => {
            hsl_to_rgb((background_hue, foreground_saturation, background_luminance))
        }
        BlendMode::Color => {
            hsl_to_rgb((foreground_hue, foreground_saturation, background_luminance))
        }
        BlendMode::Luminosity => {
            hsl_to_rgb((background_hue, background_saturation, foreground_luminance))
        }
        _ => unreachable!(),
    }
}

fn rgb_to_hsl(rgb: [f32; 3]) -> (f32, f32, f32) {
    let max = rgb[0].max(rgb[1]).max(rgb[2]);
    let min = rgb[0].min(rgb[1]).min(rgb[2]);
    let luminance = (max + min) * 0.5;
    let delta = max - min;
    if delta == 0.0 {
        return (0.0, 0.0, luminance);
    }
    let saturation = delta / (1.0 - (2.0 * luminance - 1.0).abs());
    let hue = if max == rgb[0] {
        ((rgb[1] - rgb[2]) / delta).rem_euclid(6.0)
    } else if max == rgb[1] {
        (rgb[2] - rgb[0]) / delta + 2.0
    } else {
        (rgb[0] - rgb[1]) / delta + 4.0
    } / 6.0;
    (hue, saturation, luminance)
}

pub(crate) fn hsl_to_rgb((hue, saturation, luminance): (f32, f32, f32)) -> [f32; 3] {
    let chroma = (1.0 - (2.0 * luminance - 1.0).abs()) * saturation;
    let hue_position = (hue.rem_euclid(1.0) * 6.0).rem_euclid(6.0);
    let secondary = chroma * (1.0 - ((hue_position % 2.0) - 1.0).abs());
    let match_value = luminance - chroma * 0.5;
    let rgb = if hue_position < 1.0 {
        [chroma, secondary, 0.0]
    } else if hue_position < 2.0 {
        [secondary, chroma, 0.0]
    } else if hue_position < 3.0 {
        [0.0, chroma, secondary]
    } else if hue_position < 4.0 {
        [0.0, secondary, chroma]
    } else if hue_position < 5.0 {
        [secondary, 0.0, chroma]
    } else {
        [chroma, 0.0, secondary]
    };
    [
        rgb[0] + match_value,
        rgb[1] + match_value,
        rgb[2] + match_value,
    ]
}
