//! Deterministic backend-neutral morphology references for packed RGBA8 images.

use fluxen_core::{BorderPolicy, PixelFormat, ResourceDimension, TextureDesc, TextureUsage};
use fluxen_gpu::{ComputePass, GraphError, RenderGraph, ShaderId, TextureId};

use crate::{MORPHOLOGY_ARITHMETIC_WGSL, MORPHOLOGY_WGSL};

/// Largest supported horizontal or vertical morphology radius.
pub const MAX_MORPHOLOGY_RADIUS: u32 = 255;

/// Selects the grayscale neighborhood reduction performed by the GPU morphology pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MorphologyOperation {
    /// Writes the maximum sample in the structuring element.
    Dilate,
    /// Writes the minimum sample in the structuring element.
    Erode,
}

impl MorphologyOperation {
    const fn code(self) -> u32 {
        match self {
            Self::Dilate => 0,
            Self::Erode => 1,
        }
    }
}

/// Selects a primitive or composite morphology transform for graph lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MorphologyTransform {
    /// Apply one neighborhood maximum or minimum operation.
    Primitive(MorphologyOperation),
    /// Erode followed by dilate.
    Opening,
    /// Dilate followed by erode.
    Closing,
    /// Subtract erosion from dilation.
    Gradient,
    /// Subtract opening from the projected input.
    TopHat,
    /// Subtract the projected input from closing.
    BlackHat,
}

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
    /// Lowers a binary primitive or composite transform through the shared morphology config.
    pub fn add_transform_to_graph(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
        transform: MorphologyTransform,
    ) -> Result<TextureId, MorphologyGraphError> {
        MorphologyConfig::Binary(self).add_transform_to_graph(graph, input, transform)
    }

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

/// Errors returned while lowering morphology into a neutral render graph.
#[derive(Debug, PartialEq, Eq)]
pub enum MorphologyGraphError {
    /// The graph rejected a resource or pass declaration.
    Graph(GraphError),
    /// The current GPU lowering only accepts packed normalized RGBA8 textures.
    UnsupportedFormat {
        /// Pixel format of the input texture.
        format: PixelFormat,
    },
    /// The current GPU lowering only accepts two-dimensional textures.
    UnsupportedDimension {
        /// Resource dimension of the input texture.
        dimension: ResourceDimension,
    },
}

impl std::fmt::Display for MorphologyGraphError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Graph(error) => write!(formatter, "morphology graph error: {error}"),
            Self::UnsupportedFormat { format } => {
                write!(
                    formatter,
                    "GPU morphology requires RGBA8, received {format:?}"
                )
            }
            Self::UnsupportedDimension { dimension } => write!(
                formatter,
                "GPU morphology requires a 2D texture, received {dimension:?}"
            ),
        }
    }
}

impl std::error::Error for MorphologyGraphError {}

impl From<GraphError> for MorphologyGraphError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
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

impl MorphologyConfig {
    /// Lowers a primitive morphology operation into one backend-neutral RGBA8 compute pass.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
        operation: MorphologyOperation,
    ) -> Result<TextureId, MorphologyGraphError> {
        self.add_transform_to_graph(graph, input, MorphologyTransform::Primitive(operation))
    }

    /// Lowers a primitive or composite morphology transform into graph compute passes.
    pub fn add_transform_to_graph(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
        transform: MorphologyTransform,
    ) -> Result<TextureId, MorphologyGraphError> {
        match transform {
            MorphologyTransform::Primitive(operation) => {
                self.add_primitive_to_graph(graph, input, operation)
            }
            MorphologyTransform::Opening => {
                let eroded =
                    self.add_primitive_to_graph(graph, input, MorphologyOperation::Erode)?;
                self.add_primitive_to_graph(graph, eroded, MorphologyOperation::Dilate)
            }
            MorphologyTransform::Closing => {
                let dilated =
                    self.add_primitive_to_graph(graph, input, MorphologyOperation::Dilate)?;
                self.add_primitive_to_graph(graph, dilated, MorphologyOperation::Erode)
            }
            MorphologyTransform::Gradient => {
                let dilated =
                    self.add_primitive_to_graph(graph, input, MorphologyOperation::Dilate)?;
                let eroded =
                    self.add_primitive_to_graph(graph, input, MorphologyOperation::Erode)?;
                self.add_arithmetic_to_graph(graph, [dilated, eroded], input, 0)
            }
            MorphologyTransform::TopHat => {
                let opened =
                    self.add_transform_to_graph(graph, input, MorphologyTransform::Opening)?;
                self.add_arithmetic_to_graph(graph, [input, opened], input, 1)
            }
            MorphologyTransform::BlackHat => {
                let closed =
                    self.add_transform_to_graph(graph, input, MorphologyTransform::Closing)?;
                self.add_arithmetic_to_graph(graph, [closed, input], input, 2)
            }
        }
    }

    fn add_primitive_to_graph(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
        operation: MorphologyOperation,
    ) -> Result<TextureId, MorphologyGraphError> {
        match self {
            Self::Binary(config) => config.add_to_graph(graph, input, operation),
            Self::Grayscale(config) => config.add_to_graph(graph, input, operation),
        }
    }

    fn add_arithmetic_to_graph(
        self,
        graph: &mut RenderGraph,
        reads: [TextureId; 2],
        source: TextureId,
        mode: u32,
    ) -> Result<TextureId, MorphologyGraphError> {
        let input_desc = graph
            .texture_desc(source)
            .ok_or(GraphError::UnknownTexture { texture: source })?;
        validate_texture(input_desc)?;
        let output = graph.create_texture(TextureDesc {
            format: PixelFormat::Rgba8,
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ..input_desc
        })?;
        let shader = ShaderId::new("motionforge.morphology.arithmetic");
        graph.register_wgsl(shader.clone(), MORPHOLOGY_ARITHMETIC_WGSL)?;
        graph.add_compute_pass(ComputePass {
            label: format!("morphology arithmetic {mode}"),
            shader,
            reads: reads.to_vec(),
            writes: vec![output],
            workgroups: [
                input_desc.extent.width.div_ceil(16),
                input_desc.extent.height.div_ceil(16),
                1,
            ],
            parameters: self.arithmetic_parameters(
                mode,
                input_desc.extent.width,
                input_desc.extent.height,
            ),
        })?;
        Ok(output)
    }

    fn arithmetic_parameters(self, mode: u32, width: u32, height: u32) -> Vec<u8> {
        let mut bytes = vec![0_u8; 64];
        write_u32(&mut bytes, 0, width);
        write_u32(&mut bytes, 4, height);
        write_u32(&mut bytes, 16, mode);
        write_u32(&mut bytes, 20, self.channels_code());
        write_u32(&mut bytes, 24, self.alpha_code());
        write_u32(&mut bytes, 32, self.binary_flag());
        write_u32(&mut bytes, 36, self.threshold());
        bytes
    }

    fn channels_code(self) -> u32 {
        match self.channels() {
            MorphologyChannelPolicy::Luminance => 0,
            MorphologyChannelPolicy::PerChannel => 1,
        }
    }

    fn alpha_code(self) -> u32 {
        match self.alpha() {
            MorphologyAlphaPolicy::Preserve => 0,
            MorphologyAlphaPolicy::Opaque => 1,
            MorphologyAlphaPolicy::Process => 2,
        }
    }

    fn binary_flag(self) -> u32 {
        matches!(self, Self::Binary(_)) as u32
    }

    fn threshold(self) -> u32 {
        match self {
            Self::Binary(config) => u32::from(config.threshold),
            Self::Grayscale(_) => 0,
        }
    }
}

impl GrayscaleMorphologyConfig {
    /// Lowers grayscale RGBA8 morphology into one backend-neutral compute pass.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
        operation: MorphologyOperation,
    ) -> Result<TextureId, MorphologyGraphError> {
        let input_desc = graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        validate_texture(input_desc)?;

        let output = graph.create_texture(TextureDesc {
            format: PixelFormat::Rgba8,
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ..input_desc
        })?;
        let shader = ShaderId::new("motionforge.morphology");
        graph.register_wgsl(shader.clone(), MORPHOLOGY_WGSL)?;
        graph.add_compute_pass(ComputePass {
            label: format!("grayscale morphology {operation:?}"),
            shader,
            reads: vec![input],
            writes: vec![output],
            workgroups: [
                input_desc.extent.width.div_ceil(16),
                input_desc.extent.height.div_ceil(16),
                1,
            ],
            parameters: self.parameters(
                operation,
                input_desc.extent.width,
                input_desc.extent.height,
            ),
        })?;
        Ok(output)
    }

    /// Serializes the stable uniform payload consumed by the morphology WGSL shader.
    pub fn parameters(self, operation: MorphologyOperation, width: u32, height: u32) -> Vec<u8> {
        let mut bytes = vec![0_u8; 64];
        write_u32(&mut bytes, 0, width);
        write_u32(&mut bytes, 4, height);
        write_u32(&mut bytes, 8, self.radius.x);
        write_u32(&mut bytes, 12, self.radius.y);
        write_u32(&mut bytes, 16, operation.code());
        write_u32(
            &mut bytes,
            20,
            match self.channels {
                MorphologyChannelPolicy::Luminance => 0,
                MorphologyChannelPolicy::PerChannel => 1,
            },
        );
        write_u32(
            &mut bytes,
            24,
            match self.alpha {
                MorphologyAlphaPolicy::Preserve => 0,
                MorphologyAlphaPolicy::Opaque => 1,
                MorphologyAlphaPolicy::Process => 2,
            },
        );
        let (border, value) = match self.border {
            BorderPolicy::Clamp => (0, [0.0; 4]),
            BorderPolicy::Mirror => (1, [0.0; 4]),
            BorderPolicy::Wrap => (2, [0.0; 4]),
            BorderPolicy::Constant(value) => (3, value),
            BorderPolicy::Transparent => (4, [0.0; 4]),
        };
        write_u32(&mut bytes, 28, border);
        write_u32(&mut bytes, 32, 0);
        write_u32(&mut bytes, 36, 0);
        for (index, component) in value.into_iter().enumerate() {
            write_f32(&mut bytes, 48 + index * 4, component.clamp(0.0, 1.0));
        }
        bytes
    }
}

impl BinaryMorphologyConfig {
    /// Lowers an elliptical binary primitive or composite transform into the graph.
    /// Rows use rounded ellipse extents, including the center pixel for zero radii.
    pub fn add_elliptical_to_graph(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
        transform: MorphologyTransform,
    ) -> Result<TextureId, MorphologyGraphError> {
        match transform {
            MorphologyTransform::Primitive(op) => self.add_elliptical_primitive(graph, input, op),
            MorphologyTransform::Opening => {
                let intermediate =
                    self.add_elliptical_primitive(graph, input, MorphologyOperation::Erode)?;
                self.add_elliptical_primitive(graph, intermediate, MorphologyOperation::Dilate)
            }
            MorphologyTransform::Closing => {
                let intermediate =
                    self.add_elliptical_primitive(graph, input, MorphologyOperation::Dilate)?;
                self.add_elliptical_primitive(graph, intermediate, MorphologyOperation::Erode)
            }
            MorphologyTransform::Gradient => {
                let dilated =
                    self.add_elliptical_primitive(graph, input, MorphologyOperation::Dilate)?;
                let eroded =
                    self.add_elliptical_primitive(graph, input, MorphologyOperation::Erode)?;
                MorphologyConfig::Binary(self).add_arithmetic_to_graph(
                    graph,
                    [dilated, eroded],
                    input,
                    0,
                )
            }
            MorphologyTransform::TopHat => {
                let opened =
                    self.add_elliptical_to_graph(graph, input, MorphologyTransform::Opening)?;
                MorphologyConfig::Binary(self).add_arithmetic_to_graph(
                    graph,
                    [input, opened],
                    input,
                    1,
                )
            }
            MorphologyTransform::BlackHat => {
                let closed =
                    self.add_elliptical_to_graph(graph, input, MorphologyTransform::Closing)?;
                MorphologyConfig::Binary(self).add_arithmetic_to_graph(
                    graph,
                    [closed, input],
                    input,
                    2,
                )
            }
        }
    }
    fn add_elliptical_primitive(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
        operation: MorphologyOperation,
    ) -> Result<TextureId, MorphologyGraphError> {
        let desc = graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        validate_texture(desc)?;
        let output = graph.create_texture(TextureDesc {
            format: PixelFormat::Rgba8,
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ..desc
        })?;
        let shader = ShaderId::new("motionforge.morphology");
        graph.register_wgsl(shader.clone(), MORPHOLOGY_WGSL)?;
        let mut parameters = self.parameters(operation, desc.extent.width, desc.extent.height);
        write_u32(&mut parameters, 40, 1);
        graph.add_compute_pass(ComputePass {
            label: format!("elliptical binary morphology {operation:?}"),
            shader,
            reads: vec![input],
            writes: vec![output],
            workgroups: [
                desc.extent.width.div_ceil(16),
                desc.extent.height.div_ceil(16),
                1,
            ],
            parameters,
        })?;
        Ok(output)
    }

    /// Lowers binary RGBA8 morphology with threshold-before-reduction semantics.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
        operation: MorphologyOperation,
    ) -> Result<TextureId, MorphologyGraphError> {
        let input_desc = graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        validate_texture(input_desc)?;
        let output = graph.create_texture(TextureDesc {
            format: PixelFormat::Rgba8,
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ..input_desc
        })?;
        let shader = ShaderId::new("motionforge.morphology");
        graph.register_wgsl(shader.clone(), MORPHOLOGY_WGSL)?;
        graph.add_compute_pass(ComputePass {
            label: format!("binary morphology {operation:?}"),
            shader,
            reads: vec![input],
            writes: vec![output],
            workgroups: [
                input_desc.extent.width.div_ceil(16),
                input_desc.extent.height.div_ceil(16),
                1,
            ],
            parameters: self.parameters(
                operation,
                input_desc.extent.width,
                input_desc.extent.height,
            ),
        })?;
        Ok(output)
    }

    /// Serializes the binary morphology uniform payload.
    pub fn parameters(self, operation: MorphologyOperation, width: u32, height: u32) -> Vec<u8> {
        let mut bytes = vec![0_u8; 64];
        write_u32(&mut bytes, 0, width);
        write_u32(&mut bytes, 4, height);
        write_u32(&mut bytes, 8, self.radius.x);
        write_u32(&mut bytes, 12, self.radius.y);
        write_u32(&mut bytes, 16, operation.code());
        write_u32(&mut bytes, 20, self.channels as u32);
        write_u32(&mut bytes, 24, self.alpha as u32);
        let (border, value) = match self.border {
            BorderPolicy::Clamp => (0, [0.0; 4]),
            BorderPolicy::Mirror => (1, [0.0; 4]),
            BorderPolicy::Wrap => (2, [0.0; 4]),
            BorderPolicy::Constant(value) => (3, value),
            BorderPolicy::Transparent => (4, [0.0; 4]),
        };
        write_u32(&mut bytes, 28, border);
        write_u32(&mut bytes, 32, 1);
        write_u32(&mut bytes, 36, u32::from(self.threshold));
        for (index, component) in value.into_iter().enumerate() {
            write_f32(&mut bytes, 48 + index * 4, component.clamp(0.0, 1.0));
        }
        bytes
    }
}

fn validate_texture(input_desc: TextureDesc) -> Result<(), MorphologyGraphError> {
    if input_desc.dimension != ResourceDimension::D2 {
        return Err(MorphologyGraphError::UnsupportedDimension {
            dimension: input_desc.dimension,
        });
    }
    if input_desc.format != PixelFormat::Rgba8 {
        return Err(MorphologyGraphError::UnsupportedFormat {
            format: input_desc.format,
        });
    }
    Ok(())
}

fn write_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
}

fn write_f32(bytes: &mut [u8], offset: usize, value: f32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
}

/// Errors returned by RGBA8 morphology references.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MorphologyError {
    /// Width and height must both be non-zero.
    InvalidDimensions {
        /// Image width in pixels.
        width: u32,
        /// Image height in pixels.
        height: u32,
    },
    /// The packed input length does not match the image extent.
    InputLength {
        /// Required input length in bytes.
        expected: usize,
        /// Actual input length in bytes.
        actual: usize,
    },
    /// Computing the packed image size overflowed `usize`.
    ImageTooLarge,
    /// A structuring radius exceeded the deterministic implementation limit.
    RadiusTooLarge {
        /// Maximum supported radius in pixels.
        maximum: u32,
        /// Requested horizontal radius in pixels.
        x: u32,
        /// Requested vertical radius in pixels.
        y: u32,
    },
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
