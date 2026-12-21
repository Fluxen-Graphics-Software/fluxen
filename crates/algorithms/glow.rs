use fluxen_core::ChannelRole;

use super::*;

const GLOW_PREFILTER_WGSL: &str = concat!(
    include_str!("shaders/halo_color_wgsl.wgsl"),
    include_str!("shaders/glow_prefilter_wgsl.wgsl")
);
const GLOW_COMPOSITE_WGSL: &str = concat!(
    include_str!("shaders/halo_color_wgsl.wgsl"),
    include_str!("shaders/glow_composite_wgsl.wgsl")
);

/// Selects how a linear-light halo combines with the original image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlowMode {
    /// Adds the halo to the original linear RGB.
    Add,
    /// Screens the original linear RGB with the halo clamped to the unit interval.
    Screen,
}

/// Configuration for a single-scale, coverage-preserving sRGB glow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glow {
    blur: GaussianBlur,
    intensity: f32,
    luminance_gate: Option<f32>,
    mode: GlowMode,
}

/// Errors in a Glow configuration or input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GlowError {
    /// The Gaussian support radius must be between 1 and 31 pixels.
    InvalidRadius {
        /// Radius supplied to the operation, in pixels.
        radius: u32,
    },
    /// Glow intensity must be finite and between 0 and 16.
    InvalidIntensity,
    /// An optional luminance gate must be finite and between 0 and 1.
    InvalidLuminanceGate,
    /// Semantic input metadata is incompatible with sRGB color and straight or opaque alpha.
    IncompatibleImageMetadata {
        /// Graph-local texture involved in the error.
        texture: TextureId,
    },
    /// The graph cannot declare a required resource or pass.
    Graph(GraphError),
}

impl std::fmt::Display for GlowError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidRadius { radius } => {
                write!(
                    formatter,
                    "Glow radius must be between 1 and 31, got {radius}"
                )
            }
            Self::InvalidIntensity => {
                formatter.write_str("Glow intensity must be finite and between 0 and 16")
            }
            Self::InvalidLuminanceGate => {
                formatter.write_str("Glow luminance gate must be finite and between 0 and 1")
            }
            Self::IncompatibleImageMetadata { texture } => write!(
                formatter,
                "Glow requires sRGB color with straight or opaque alpha in texture {texture:?}"
            ),
            Self::Graph(error) => write!(formatter, "Glow graph error: {error}"),
        }
    }
}

impl std::error::Error for GlowError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Graph(error) => Some(error),
            _ => None,
        }
    }
}

impl From<GraphError> for GlowError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
}

impl Glow {
    /// Creates a glow with a radius in source pixels, a linear intensity from 0 to 16, and an
    /// optional linear Rec.709 luminance minimum from 0 to 1. The Gaussian sigma is radius / 3.
    pub fn new(
        radius: u32,
        intensity: f32,
        luminance_gate: Option<f32>,
        mode: GlowMode,
    ) -> Result<Self, GlowError> {
        let blur = GaussianBlur::new(radius, radius as f32 / 3.0)
            .map_err(|_| GlowError::InvalidRadius { radius })?;
        if !(0.0..=16.0).contains(&intensity) {
            return Err(GlowError::InvalidIntensity);
        }
        if luminance_gate.is_some_and(|gate| !(0.0..=1.0).contains(&gate)) {
            return Err(GlowError::InvalidLuminanceGate);
        }
        Ok(Self {
            blur,
            intensity,
            luminance_gate,
            mode,
        })
    }

    /// Declares Glow on one single-layer, single-mip 2D RGBA8 texture. Inputs without semantic
    /// metadata are interpreted as straight-alpha sRGB. Opaque inputs ignore stored alpha for
    /// emission and compositing. The output preserves stored alpha and hidden RGB for straight
    /// alpha, and final SDR encoding saturates the additive result.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, GlowError> {
        let input_desc = graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        if input_desc.dimension != ResourceDimension::D2
            || input_desc.format != PixelFormat::Rgba8
            || input_desc.mip_levels != 1
            || input_desc.array_layers != 1
        {
            return Err(GraphError::UnsupportedTextureFormat { texture: input }.into());
        }
        let image_desc = graph.image_desc(input).cloned();
        let opaque = if let Some(image) = &image_desc {
            let opaque = image.color.alpha_mode == AlphaMode::Opaque;
            let rgba = [
                ChannelRole::Red,
                ChannelRole::Green,
                ChannelRole::Blue,
                ChannelRole::Alpha,
            ];
            let has_color_channels =
                image.channels == rgba || opaque && image.channels == rgba[..3];
            if image.kind != fluxen_core::ImageKind::Color
                || image.color.color_space != ColorSpace::Srgb
                || !matches!(
                    image.color.alpha_mode,
                    AlphaMode::Straight | AlphaMode::Opaque
                )
                || !has_color_channels
            {
                return Err(GlowError::IncompatibleImageMetadata { texture: input });
            }
            opaque
        } else {
            false
        };
        if self.intensity == 0.0 {
            return Ok(input);
        }
        if !input_desc.usage.contains(TextureUsage::SAMPLED) {
            return Err(GraphError::MissingTextureUsage {
                texture: input,
                required: TextureUsage::SAMPLED,
            }
            .into());
        }

        let width = input_desc.extent.width;
        let height = input_desc.extent.height;
        let workgroups = self.blur.workgroups(input_desc.extent, [16, 16]);
        let prefilter = ShaderId::new("motionforge.glow.prefilter");
        let composite = ShaderId::new("motionforge.glow.composite");
        graph.register_wgsl(prefilter.clone(), GLOW_PREFILTER_WGSL)?;
        graph.register_wgsl(composite.clone(), GLOW_COMPOSITE_WGSL)?;
        graph.register_wgsl(
            ShaderId::new("motionforge.gaussian.horizontal"),
            GAUSSIAN_HORIZONTAL_WGSL,
        )?;
        graph.register_wgsl(
            ShaderId::new("motionforge.gaussian.vertical"),
            GAUSSIAN_VERTICAL_WGSL,
        )?;

        let emission = graph.create_texture(TextureDesc::rgba32_float_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        graph.add_compute_pass(ComputePass {
            label: "Glow linear emission".into(),
            shader: prefilter,
            reads: vec![input],
            writes: vec![emission],
            workgroups,
            parameters: [
                self.luminance_gate.unwrap_or(0.0).to_bits(),
                u32::from(opaque),
                0,
                0,
            ]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect(),
        })?;
        let halo = self.blur.add_to_graph(graph, emission)?;
        let output_desc =
            TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED | TextureUsage::STORAGE);
        let output = match image_desc {
            Some(mut image) => {
                image.texture = output_desc;
                graph.create_image(image)?
            }
            None => graph.create_texture(output_desc)?,
        };
        graph.add_compute_pass(ComputePass {
            label: "Glow composite".into(),
            shader: composite,
            reads: vec![input, halo],
            writes: vec![output],
            workgroups,
            parameters: [
                self.intensity.to_bits(),
                u32::from(self.mode == GlowMode::Screen),
                u32::from(opaque),
                0,
            ]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect(),
        })?;
        Ok(output)
    }
}
