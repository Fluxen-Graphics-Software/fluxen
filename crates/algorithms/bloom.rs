use fluxen_core::{ChannelRole, ImageKind};

use super::*;

const BLOOM_PREFILTER_WGSL: &str = concat!(
    include_str!("shaders/halo_color_wgsl.wgsl"),
    include_str!("shaders/bloom_prefilter_wgsl.wgsl")
);
const BLOOM_DOWNSAMPLE_WGSL: &str = include_str!("shaders/focus_downsample_wgsl.wgsl");
const BLOOM_RECONSTRUCT_WGSL: &str = concat!(
    include_str!("shaders/bloom_restore_wgsl.wgsl"),
    include_str!("shaders/bloom_reconstruct_wgsl.wgsl")
);
const BLOOM_COMPOSITE_WGSL: &str = concat!(
    include_str!("shaders/halo_color_wgsl.wgsl"),
    include_str!("shaders/bloom_restore_wgsl.wgsl"),
    include_str!("shaders/bloom_composite_wgsl.wgsl")
);

/// Configuration for a multiscale, coverage-preserving sRGB bloom.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bloom {
    radius: u32,
    intensity: f32,
    threshold: f32,
    knee: f32,
}

/// Errors in a Bloom configuration or input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BloomError {
    /// The source-space scale reach must be between 2 and 32 pixels.
    InvalidRadius {
        /// Radius supplied to the operation, in pixels.
        radius: u32,
    },
    /// Bloom intensity must be finite and between 0 and 16.
    InvalidIntensity,
    /// The linear luminance threshold must be finite and between 0 and 1.
    InvalidThreshold,
    /// The soft-knee half-width must be finite and between 0 and 1.
    InvalidKnee,
    /// Semantic input metadata is incompatible with sRGB color and straight or opaque alpha.
    IncompatibleImageMetadata {
        /// Graph-local texture involved in the error.
        texture: TextureId,
    },
    /// The graph cannot declare a required resource or pass.
    Graph(GraphError),
}

impl std::fmt::Display for BloomError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidRadius { radius } => {
                write!(
                    formatter,
                    "Bloom radius must be between 2 and 32, got {radius}"
                )
            }
            Self::InvalidIntensity => {
                formatter.write_str("Bloom intensity must be finite and between 0 and 16")
            }
            Self::InvalidThreshold => {
                formatter.write_str("Bloom threshold must be finite and between 0 and 1")
            }
            Self::InvalidKnee => {
                formatter.write_str("Bloom knee must be finite and between 0 and 1")
            }
            Self::IncompatibleImageMetadata { texture } => write!(
                formatter,
                "Bloom requires sRGB color with straight or opaque alpha in texture {texture:?}"
            ),
            Self::Graph(error) => write!(formatter, "Bloom graph error: {error}"),
        }
    }
}

impl std::error::Error for BloomError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Graph(error) => Some(error),
            _ => None,
        }
    }
}

impl From<GraphError> for BloomError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
}

impl Bloom {
    /// Creates a bloom with a source-space radius from 2 to 32 and a linear intensity from
    /// 0 to 16. Radius sets the half-resolution pyramid budget to `1 + floor(log2(radius))`,
    /// limited by the first 1×1 level. Threshold and knee use linear luminance units from
    /// 0 to 1. A zero or subnormal knee uses the hard-threshold limit.
    pub fn new(radius: u32, intensity: f32, threshold: f32, knee: f32) -> Result<Self, BloomError> {
        if !(2..=32).contains(&radius) {
            return Err(BloomError::InvalidRadius { radius });
        }
        if !(0.0..=16.0).contains(&intensity) {
            return Err(BloomError::InvalidIntensity);
        }
        if !(0.0..=1.0).contains(&threshold) {
            return Err(BloomError::InvalidThreshold);
        }
        if !(0.0..=1.0).contains(&knee) {
            return Err(BloomError::InvalidKnee);
        }
        Ok(Self {
            radius,
            intensity,
            threshold,
            knee: if knee.is_subnormal() { 0.0 } else { knee },
        })
    }

    /// Declares Bloom on a single-layer, single-mip 2D RGBA8 texture with an sRGB color
    /// interpretation. Straight-alpha input weights emission by source alpha and retains
    /// hidden RGB at fully transparent destinations. Opaque input treats stored alpha
    /// as non-semantic; either interpretation retains the original alpha bytes.
    /// Missing semantic metadata implies straight-alpha sRGB.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, BloomError> {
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
            if image.kind != ImageKind::Color
                || image.color.color_space != ColorSpace::Srgb
                || !matches!(
                    image.color.alpha_mode,
                    AlphaMode::Straight | AlphaMode::Opaque
                )
                || !has_color_channels
            {
                return Err(BloomError::IncompatibleImageMetadata { texture: input });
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

        let prefilter = ShaderId::new("motionforge.bloom.prefilter");
        let downsample = ShaderId::new("motionforge.bloom.downsample");
        let reconstruct = ShaderId::new("motionforge.bloom.reconstruct");
        let composite = ShaderId::new("motionforge.bloom.composite");
        graph.register_wgsl(prefilter.clone(), BLOOM_PREFILTER_WGSL)?;
        graph.register_wgsl(downsample.clone(), BLOOM_DOWNSAMPLE_WGSL)?;
        graph.register_wgsl(reconstruct.clone(), BLOOM_RECONSTRUCT_WGSL)?;
        graph.register_wgsl(composite.clone(), BLOOM_COMPOSITE_WGSL)?;
        graph.register_wgsl(
            ShaderId::new("motionforge.gaussian.horizontal"),
            GAUSSIAN_HORIZONTAL_WGSL,
        )?;
        graph.register_wgsl(
            ShaderId::new("motionforge.gaussian.vertical"),
            GAUSSIAN_VERTICAL_WGSL,
        )?;

        let mut extent = half_extent(input_desc.extent);
        let mut unblurred = float_texture(graph, extent)?;
        graph.add_compute_pass(ComputePass {
            label: "Bloom extraction and first downsample".into(),
            shader: prefilter,
            reads: vec![input],
            writes: vec![unblurred],
            workgroups: workgroups(extent),
            parameters: uniform([
                self.threshold.to_bits(),
                self.knee.to_bits(),
                u32::from(opaque),
                0,
            ]),
        })?;

        let blur = GaussianBlur {
            radius: 2,
            sigma: 1.0,
        };
        let level_budget = 1 + self.radius.ilog2();
        let mut bands = Vec::with_capacity(level_budget as usize);
        for level in 0..level_budget {
            let blurred = blur.add_to_graph(graph, unblurred)?;
            bands.push((extent, blurred));
            if (extent.width == 1 && extent.height == 1) || level + 1 == level_budget {
                break;
            }

            let next_extent = half_extent(extent);
            let next = float_texture(graph, next_extent)?;
            graph.add_compute_pass(ComputePass {
                label: format!("Bloom downsample level {}", level + 2),
                shader: downsample.clone(),
                reads: vec![unblurred],
                writes: vec![next],
                workgroups: workgroups(next_extent),
                parameters: uniform([
                    extent.width,
                    extent.height,
                    next_extent.width,
                    next_extent.height,
                ]),
            })?;
            unblurred = next;
            extent = next_extent;
        }

        let strength = self.intensity / bands.len() as f32;
        let mut halo = bands.pop().expect("Bloom always creates the first band").1;
        while let Some((parent_extent, band)) = bands.pop() {
            let combined = float_texture(graph, parent_extent)?;
            graph.add_compute_pass(ComputePass {
                label: "Bloom restore and accumulate level".into(),
                shader: reconstruct.clone(),
                reads: vec![band, halo],
                writes: vec![combined],
                workgroups: workgroups(parent_extent),
                parameters: uniform([parent_extent.width, parent_extent.height, 0, 0]),
            })?;
            halo = combined;
        }

        let output_desc = TextureDesc::rgba8_2d(
            input_desc.extent.width,
            input_desc.extent.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        );
        let output = if let Some(mut image) = image_desc {
            image.texture = output_desc;
            graph.create_image(image)?
        } else {
            graph.create_texture(output_desc)?
        };
        graph.add_compute_pass(ComputePass {
            label: "Bloom restore and composite".into(),
            shader: composite,
            reads: vec![input, halo],
            writes: vec![output],
            workgroups: workgroups(input_desc.extent),
            parameters: uniform([strength.to_bits(), u32::from(opaque), 0, 0]),
        })?;
        Ok(output)
    }
}

fn half_extent(extent: Extent) -> Extent {
    Extent::new_2d(extent.width.div_ceil(2), extent.height.div_ceil(2))
}

fn float_texture(graph: &mut RenderGraph, extent: Extent) -> Result<TextureId, GraphError> {
    graph.create_texture(TextureDesc::rgba32_float_2d(
        extent.width,
        extent.height,
        TextureUsage::SAMPLED | TextureUsage::STORAGE,
    ))
}

fn workgroups(extent: Extent) -> [u32; 3] {
    [extent.width.div_ceil(16), extent.height.div_ceil(16), 1]
}

fn uniform(words: [u32; 4]) -> Vec<u8> {
    words.into_iter().flat_map(u32::to_ne_bytes).collect()
}
