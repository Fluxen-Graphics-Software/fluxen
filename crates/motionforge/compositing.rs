//! Canonical graph-level compositing helpers.

use motionforge_algorithms::{
    AffineWarp, BilinearTranslationWarp, Blend, BrightnessContrast, ColorConversion, ColorGrade,
    Curves, Deflicker, Exposure, Gamma, GaussianBlur, HueRotate, LensFlare, Levels, LiftGammaGain,
    Lut3d, MorphologyConfig, MorphologyOperation, MorphologyTransform, ProjectiveWarp, Saturation,
    Sharpen, TranslationWarp, Vibrance, WhiteBalance,
};
use motionforge_core::{Extent, ResourceDimension, TensorLayout};
use motionforge_fx::{
    AffineWarpEffect, BilinearTranslationWarpEffect, BlendEffect, BrightnessContrastEffect,
    ColorGradeEffect, CurvesEffect, DeflickerEffect, EffectChain, EffectContext, EffectError,
    EffectNode, ExposureEffect, FrameInterpolationEffect, GammaEffect, GaussianBlurEffect,
    HueRotateEffect, LensFlareEffect, LevelsEffect, LiftGammaGainEffect, Lut3dEffect,
    MorphologyEffect, ProjectiveWarpEffect, SaturationEffect, ShaderEffect, SharpenEffect,
    SobelEffect, TranslationWarpEffect, VibranceEffect, WhiteBalanceEffect,
};
use motionforge_gpu::{
    GraphError, GraphNode, RenderGraph, ScalarType, TensorConversionKind, TensorConversionPass,
    TensorConversionPlacement, TensorDescriptor, TensorDescriptorError, TensorId, TensorMemory,
    TensorResource, TensorShape, TextureId,
};

/// A two-input layer-compositing operation for [`crate::graph::RenderGraph`].
///
/// Unary image effects are attached to the graph through unary nodes. A blend node remains
/// graph-level because it consumes independent background and foreground resources and may also
/// consume a mask.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlendNode {
    background: TextureId,
    foreground: TextureId,
    mask: Option<TextureId>,
    config: Blend,
}

/// A generic graph node for a standard unary effect.
///
/// The effect remains responsible for declaring its passes and typed validation; this node only
/// supplies the explicit graph input and routes the declaration through [`RenderGraph::attach`].
/// It never allocates backend resources or submits work itself.
pub struct UnaryEffectNode<E> {
    input: TextureId,
    effect: E,
}

/// Compatibility name for [`UnaryEffectNode`].
///
/// New code should prefer a named direct node when one exists, or [`UnaryEffectNode`] for a
/// generic application-defined effect.
pub type UnaryNode<E> = UnaryEffectNode<E>;

/// Typed validation failures for graph image/tensor conversion nodes.
#[derive(Debug, PartialEq, Eq)]
pub enum TensorConversionError {
    /// The graph rejected a referenced resource or declaration.
    Graph(GraphError),
    /// The tensor is outside the static contiguous F32 conversion contract.
    InvalidTensorDescriptor(TensorDescriptorError),
    /// The texture dimension is not a 2D image supported by this conversion slice.
    UnsupportedTextureDimension { actual: ResourceDimension },
    /// The tensor shape does not describe the image extent.
    ExtentMismatch { expected: Extent, actual: Extent },
    /// The conversion requires an explicit texture usage flag.
    MissingTextureUsage {
        texture: TextureId,
        required: motionforge_core::TextureUsage,
    },
    /// The generated output texture is missing an explicit staging usage flag.
    MissingOutputTextureUsage {
        required: motionforge_core::TextureUsage,
    },
    /// The current image contract requires four channels.
    UnsupportedChannelCount { actual: usize },
}

impl std::fmt::Display for TensorConversionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Graph(error) => write!(formatter, "tensor conversion graph error: {error}"),
            Self::InvalidTensorDescriptor(error) => {
                write!(formatter, "invalid image/tensor descriptor: {error}")
            }
            Self::UnsupportedTextureDimension { actual } => {
                write!(
                    formatter,
                    "image/tensor conversion does not support {actual:?} textures"
                )
            }
            Self::ExtentMismatch { expected, actual } => write!(
                formatter,
                "image extent {expected:?} does not match tensor extent {actual:?}"
            ),
            Self::MissingTextureUsage { texture, required } => write!(
                formatter,
                "conversion texture {texture:?} is missing required usage {required:?}"
            ),
            Self::MissingOutputTextureUsage { required } => write!(
                formatter,
                "conversion output texture is missing required usage {required:?}"
            ),
            Self::UnsupportedChannelCount { actual } => {
                write!(
                    formatter,
                    "image/tensor conversion requires four channels, got {actual}"
                )
            }
        }
    }
}

impl std::error::Error for TensorConversionError {}

impl From<GraphError> for TensorConversionError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
}

/// A graph node that binds an explicit history texture to a temporal effect.
pub struct TemporalNode<E> {
    input: TextureId,
    history: Option<TextureId>,
    effect: E,
}

impl<E> TemporalNode<E> {
    /// Creates a temporal node. A history texture must be supplied before attachment when the
    /// effect reports a non-zero history requirement.
    pub const fn new(input: TextureId, effect: E) -> Self {
        Self {
            input,
            history: None,
            effect,
        }
    }

    /// Creates a temporal node with its history binding already attached.
    pub const fn new_with_history(input: TextureId, history: TextureId, effect: E) -> Self {
        Self {
            input,
            history: Some(history),
            effect,
        }
    }

    /// Binds the graph-local persistent history resource used by the effect.
    pub const fn with_history_texture(mut self, history: TextureId) -> Self {
        self.history = Some(history);
        self
    }

    /// Returns the explicitly bound history resource, if any.
    pub const fn history_texture(&self) -> Option<TextureId> {
        self.history
    }
}

impl<E: EffectNode> TemporalNode<E> {
    /// Returns the scheduling requirements declared by the wrapped effect.
    pub fn temporal_requirements(&self) -> motionforge_core::TemporalRequirements {
        self.effect.temporal_requirements()
    }
}

impl<E: EffectNode> GraphNode for TemporalNode<E> {
    type Output = TextureId;
    type Error = EffectError;

    fn attach(mut self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        let requirements = self.effect.temporal_requirements();
        if requirements.history > 0 && self.history.is_none() {
            return Err(EffectError::MissingHistory);
        }
        let mut context = EffectContext::new(graph);
        if let Some(history) = self.history {
            context = context.with_history_texture(history);
        }
        self.effect.build(&mut context, self.input)
    }
}

/// A two-input graph node for typed frame interpolation.
pub struct FrameInterpolationNode {
    first: TextureId,
    second: TextureId,
    effect: FrameInterpolationEffect,
}

impl FrameInterpolationNode {
    /// Creates an interpolation node with two explicit frame resources.
    pub const fn new(
        first: TextureId,
        second: TextureId,
        config: motionforge_algorithms::FrameInterpolation,
    ) -> Self {
        Self::from_effect(first, second, FrameInterpolationEffect::new(config))
    }

    /// Creates an interpolation node from a configured effect.
    pub const fn from_effect(
        first: TextureId,
        second: TextureId,
        effect: FrameInterpolationEffect,
    ) -> Self {
        Self {
            first,
            second,
            effect,
        }
    }
}

impl GraphNode for FrameInterpolationNode {
    type Output = TextureId;
    type Error = EffectError;

    fn attach(mut self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        let mut context = EffectContext::new(graph);
        self.effect
            .build_pair(&mut context, self.first, self.second)
    }
}

/// A graph node that declares an explicit host-staged image-to-tensor conversion.
pub struct ImageToTensorNode {
    input: TextureId,
    descriptor: TensorDescriptor,
}

impl ImageToTensorNode {
    /// Creates an image-to-tensor node using a static contiguous F32 tensor descriptor.
    pub const fn new(input: TextureId, descriptor: TensorDescriptor) -> Self {
        Self { input, descriptor }
    }
}

impl GraphNode for ImageToTensorNode {
    type Output = TensorId;
    type Error = TensorConversionError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        let texture =
            validate_image_texture(graph, self.input, motionforge_core::TextureUsage::COPY_SRC)?;
        validate_image_tensor_descriptor(&self.descriptor, texture.extent)?;
        let tensor = graph.create_tensor(TensorResource::new(
            "motionforge.image-to-tensor",
            self.descriptor,
        ))?;
        graph.add_tensor_conversion_pass(TensorConversionPass {
            label: "motionforge.image-to-tensor".into(),
            kind: TensorConversionKind::ImageToTensor,
            texture: self.input,
            tensor,
            placement: TensorConversionPlacement::HostStaging {
                readback_copies: 1,
                upload_copies: 0,
            },
        })?;
        Ok(tensor)
    }
}

/// A graph node that declares an explicit host-staged tensor-to-image conversion.
pub struct TensorToImageNode {
    input: TensorId,
    output: motionforge_core::TextureDesc,
}

impl TensorToImageNode {
    /// Creates a tensor-to-image node with an explicit 2D output descriptor.
    pub const fn new(input: TensorId, output: motionforge_core::TextureDesc) -> Self {
        Self { input, output }
    }
}

impl GraphNode for TensorToImageNode {
    type Output = TextureId;
    type Error = TensorConversionError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        let descriptor = graph
            .tensor_descriptor(self.input)
            .ok_or(GraphError::UnknownTensor { tensor: self.input })?;
        let extent = tensor_image_extent(descriptor)?;
        validate_output_texture(
            self.output,
            extent,
            motionforge_core::TextureUsage::COPY_DST,
        )?;
        let output = graph.create_texture(self.output)?;
        graph.add_tensor_conversion_pass(TensorConversionPass {
            label: "motionforge.tensor-to-image".into(),
            kind: TensorConversionKind::TensorToImage,
            texture: output,
            tensor: self.input,
            placement: TensorConversionPlacement::HostStaging {
                readback_copies: 0,
                upload_copies: 1,
            },
        })?;
        Ok(output)
    }
}

fn validate_image_texture(
    graph: &RenderGraph,
    texture: TextureId,
    required: motionforge_core::TextureUsage,
) -> Result<motionforge_core::TextureDesc, TensorConversionError> {
    let descriptor = graph
        .texture_desc(texture)
        .ok_or(GraphError::UnknownTexture { texture })?;
    if descriptor.dimension != ResourceDimension::D2 {
        return Err(TensorConversionError::UnsupportedTextureDimension {
            actual: descriptor.dimension,
        });
    }
    if !descriptor.usage.contains(required) {
        return Err(TensorConversionError::MissingTextureUsage { texture, required });
    }
    Ok(descriptor)
}

fn validate_output_texture(
    descriptor: motionforge_core::TextureDesc,
    expected: Extent,
    required: motionforge_core::TextureUsage,
) -> Result<(), TensorConversionError> {
    if descriptor.dimension != ResourceDimension::D2 {
        return Err(TensorConversionError::UnsupportedTextureDimension {
            actual: descriptor.dimension,
        });
    }
    if descriptor.extent != expected {
        return Err(TensorConversionError::ExtentMismatch {
            expected,
            actual: descriptor.extent,
        });
    }
    if !descriptor.usage.contains(required) {
        return Err(TensorConversionError::MissingOutputTextureUsage { required });
    }
    Ok(())
}

fn validate_image_tensor_descriptor(
    descriptor: &TensorDescriptor,
    extent: Extent,
) -> Result<(), TensorConversionError> {
    descriptor
        .validate()
        .map_err(TensorConversionError::InvalidTensorDescriptor)?;
    if descriptor.scalar != ScalarType::F32
        || !matches!(
            descriptor.memory,
            TensorMemory::Host | TensorMemory::BackendStaging
        )
    {
        return Err(TensorConversionError::InvalidTensorDescriptor(
            TensorDescriptorError::UnsupportedScalar {
                scalar: descriptor.scalar,
            },
        ));
    }
    let actual = tensor_image_extent(descriptor)?;
    if actual != extent {
        return Err(TensorConversionError::ExtentMismatch {
            expected: extent,
            actual,
        });
    }
    Ok(())
}

fn tensor_image_extent(descriptor: &TensorDescriptor) -> Result<Extent, TensorConversionError> {
    let TensorShape::Static(shape) = &descriptor.shape else {
        return Err(TensorConversionError::InvalidTensorDescriptor(
            TensorDescriptorError::SymbolicShapeUnsupported,
        ));
    };
    let (width, height, channels) = match descriptor.layout {
        TensorLayout::CHW if shape.len() == 3 => (shape[2], shape[1], shape[0]),
        TensorLayout::HWC if shape.len() == 3 => (shape[1], shape[0], shape[2]),
        TensorLayout::NCHW if shape.len() == 4 && shape[0] == 1 => (shape[3], shape[2], shape[1]),
        TensorLayout::NHWC if shape.len() == 4 && shape[0] == 1 => (shape[2], shape[1], shape[3]),
        _ => {
            return Err(TensorConversionError::InvalidTensorDescriptor(
                TensorDescriptorError::LayoutRankMismatch {
                    layout: descriptor.layout.clone(),
                    expected: match descriptor.layout {
                        TensorLayout::CHW | TensorLayout::HWC => 3,
                        TensorLayout::NCHW | TensorLayout::NHWC => 4,
                        TensorLayout::C => 1,
                        TensorLayout::Strided(_) => 0,
                    },
                    actual: shape.len(),
                },
            ));
        }
    };
    if channels != 4 {
        return Err(TensorConversionError::UnsupportedChannelCount { actual: channels });
    }
    let width = u32::try_from(width).map_err(|_| {
        TensorConversionError::InvalidTensorDescriptor(TensorDescriptorError::SizeOverflow)
    })?;
    let height = u32::try_from(height).map_err(|_| {
        TensorConversionError::InvalidTensorDescriptor(TensorDescriptorError::SizeOverflow)
    })?;
    Ok(Extent {
        width,
        height,
        depth: 1,
    })
}

/// A graph-composable sequence of unary effects.
///
/// This is the graph-first equivalent of a linear pipeline segment. It can be placed before or
/// after a multi-input node without exposing execution or readback machinery.
pub struct EffectChainNode {
    input: TextureId,
    effects: EffectChain,
}

impl EffectChainNode {
    /// Creates an empty effect-chain segment starting at `input`.
    pub fn new(input: TextureId) -> Self {
        Self {
            input,
            effects: EffectChain::new(),
        }
    }

    /// Appends a unary effect to this graph segment.
    pub fn push<E: EffectNode + 'static>(&mut self, effect: E) -> &mut Self {
        self.effects.push(effect);
        self
    }

    /// Returns this graph segment after appending a unary effect.
    pub fn with_effect<E: EffectNode + 'static>(mut self, effect: E) -> Self {
        self.push(effect);
        self
    }
}

impl<E> UnaryEffectNode<E> {
    /// Creates a graph node that applies `effect` to `input`.
    pub const fn new(input: TextureId, effect: E) -> Self {
        Self { input, effect }
    }
}

impl<E: EffectNode> GraphNode for UnaryEffectNode<E> {
    type Output = TextureId;
    type Error = EffectError;

    fn attach(mut self, graph: &mut RenderGraph) -> Result<TextureId, EffectError> {
        let mut context = EffectContext::new(graph);
        self.effect.build(&mut context, self.input)
    }
}

macro_rules! define_unary_effect_node {
    ($(#[$meta:meta])* $name:ident, $effect:ty, $config:ty) => {
        $(#[$meta])*
        pub struct $name {
            inner: UnaryEffectNode<$effect>,
        }

        impl $name {
            /// Creates the named graph node from its validated effect configuration.
            pub const fn new(input: TextureId, config: $config) -> Self {
                Self::from_effect(input, <$effect>::new(config))
            }

            /// Creates the named graph node from a fully configured underlying effect.
            pub const fn from_effect(input: TextureId, effect: $effect) -> Self {
                Self {
                    inner: UnaryEffectNode::new(input, effect),
                }
            }
        }

        impl GraphNode for $name {
            type Output = TextureId;
            type Error = EffectError;

            fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
                self.inner.attach(graph)
            }
        }
    };
}

define_unary_effect_node!(
    /// A graph node for the existing separable Gaussian blur effect.
    BlurNode,
    GaussianBlurEffect,
    GaussianBlur
);

/// A graph node for the existing Sobel edge-gradient effect.
pub struct SobelNode {
    inner: UnaryEffectNode<SobelEffect>,
}

impl SobelNode {
    /// Creates a Sobel graph node for `input`.
    pub const fn new(input: TextureId) -> Self {
        Self {
            inner: UnaryEffectNode::new(input, SobelEffect),
        }
    }
}

impl GraphNode for SobelNode {
    type Output = TextureId;
    type Error = EffectError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.inner.attach(graph)
    }
}

define_unary_effect_node!(
    /// A graph node for the existing professional levels adjustment.
    LevelsNode,
    LevelsEffect,
    Levels
);

/// A graph node for the fused professional color-grade effect with an optional 3D LUT.
pub struct ColorGradeNode {
    inner: UnaryEffectNode<ColorGradeEffect>,
}

impl ColorGradeNode {
    /// Creates a fused color-grade node without a LUT.
    pub const fn new(input: TextureId, config: ColorGrade) -> Self {
        Self::from_effect(input, ColorGradeEffect::new(config))
    }

    /// Creates a color-grade node from a fully configured effect.
    pub const fn from_effect(input: TextureId, effect: ColorGradeEffect) -> Self {
        Self {
            inner: UnaryEffectNode::new(input, effect),
        }
    }

    /// Applies a 3D LUT after the primary grade in the same compute pass.
    pub fn with_lut(mut self, lut: motionforge_algorithms::Lut3d) -> Self {
        self.inner.effect = self.inner.effect.with_lut(lut);
        self
    }
}

impl GraphNode for ColorGradeNode {
    type Output = TextureId;
    type Error = EffectError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.inner.attach(graph)
    }
}

define_unary_effect_node!(
    /// A graph node for integer translation warp.
    WarpNode,
    TranslationWarpEffect,
    TranslationWarp
);

define_unary_effect_node!(
    /// A graph node for the existing sharpen effect.
    SharpenNode,
    SharpenEffect,
    Sharpen
);

/// A direct graph node for typed grayscale RGBA8 dilation or erosion.
pub struct MorphologyNode {
    inner: UnaryEffectNode<MorphologyEffect>,
}

impl MorphologyNode {
    /// Creates a morphology node with an explicit operation and configuration.
    pub const fn new(
        input: TextureId,
        config: MorphologyConfig,
        operation: MorphologyOperation,
    ) -> Self {
        Self::from_effect(input, MorphologyEffect::new(config, operation))
    }

    /// Creates a morphology node from a fully configured effect.
    pub const fn from_effect(input: TextureId, effect: MorphologyEffect) -> Self {
        Self {
            inner: UnaryEffectNode::new(input, effect),
        }
    }

    /// Creates a morphology node for a primitive or composite transform.
    pub const fn with_transform(
        input: TextureId,
        config: MorphologyConfig,
        transform: MorphologyTransform,
    ) -> Self {
        Self::from_effect(input, MorphologyEffect::with_transform(config, transform))
    }
}

impl GraphNode for MorphologyNode {
    type Output = TextureId;
    type Error = EffectError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.inner.attach(graph)
    }
}

define_unary_effect_node!(
    /// A graph node for subpixel bilinear translation warp.
    BilinearWarpNode,
    BilinearTranslationWarpEffect,
    BilinearTranslationWarp
);

/// A graph node for affine warp with an optional explicit output extent.
pub struct AffineWarpNode {
    inner: UnaryEffectNode<AffineWarpEffect>,
    output_extent: Option<Extent>,
}

impl AffineWarpNode {
    /// Creates an affine-warp node whose output preserves the input extent.
    pub const fn new(input: TextureId, config: AffineWarp) -> Self {
        Self::from_effect(input, AffineWarpEffect::new(config))
    }

    /// Creates an affine-warp node from a configured effect.
    pub const fn from_effect(input: TextureId, effect: AffineWarpEffect) -> Self {
        Self {
            inner: UnaryEffectNode::new(input, effect),
            output_extent: None,
        }
    }

    /// Sets an explicit output extent, allowing crop or canvas-size changes during the warp.
    ///
    /// Without this setting, the node derives its output extent from the graph input descriptor.
    pub const fn with_output_extent(mut self, output_extent: Extent) -> Self {
        self.output_extent = Some(output_extent);
        self
    }
}

impl GraphNode for AffineWarpNode {
    type Output = TextureId;
    type Error = EffectError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        if let Some(output_extent) = self.output_extent {
            self.inner
                .effect
                .config
                .add_to_graph_with_extent(graph, self.inner.input, output_extent)
                .map_err(EffectError::from)
        } else {
            self.inner.attach(graph)
        }
    }
}

define_unary_effect_node!(
    /// A graph node for projective warp.
    ProjectiveWarpNode,
    ProjectiveWarpEffect,
    ProjectiveWarp
);

define_unary_effect_node!(
    /// A graph node for exposure adjustment.
    ExposureNode,
    ExposureEffect,
    Exposure
);

define_unary_effect_node!(
    /// A graph node for brightness and contrast adjustment.
    BrightnessContrastNode,
    BrightnessContrastEffect,
    BrightnessContrast
);

define_unary_effect_node!(
    /// A graph node for standalone gamma adjustment.
    GammaNode,
    GammaEffect,
    Gamma
);

define_unary_effect_node!(
    /// A graph node for per-channel curves.
    CurvesNode,
    CurvesEffect,
    Curves
);

define_unary_effect_node!(
    /// A graph node for white-balance adjustment.
    WhiteBalanceNode,
    WhiteBalanceEffect,
    WhiteBalance
);

define_unary_effect_node!(
    /// A graph node for three-way lift, gamma, and gain correction.
    LiftGammaGainNode,
    LiftGammaGainEffect,
    LiftGammaGain
);

define_unary_effect_node!(
    /// A graph node for luma-preserving saturation adjustment.
    SaturationNode,
    SaturationEffect,
    Saturation
);

define_unary_effect_node!(
    /// A graph node for adaptive vibrance adjustment.
    VibranceNode,
    VibranceEffect,
    Vibrance
);

define_unary_effect_node!(
    /// A graph node for hue rotation.
    HueRotateNode,
    HueRotateEffect,
    HueRotate
);

define_unary_effect_node!(
    /// A graph node for a 3D LUT color transform.
    Lut3dNode,
    Lut3dEffect,
    Lut3d
);

define_unary_effect_node!(
    /// A graph node for a procedural optical flare.
    OpticalFlareNode,
    LensFlareEffect,
    LensFlare
);

/// A graph node for host-measured deflicker correction.
pub struct DeflickerNode {
    inner: UnaryEffectNode<DeflickerEffect>,
}

impl DeflickerNode {
    /// Creates a deflicker node from a policy and the current frame luminance measurement.
    pub fn new(
        input: TextureId,
        config: Deflicker,
        measured_luminance: f32,
    ) -> Result<Self, EffectError> {
        Ok(Self::from_effect(
            input,
            DeflickerEffect::new(config, measured_luminance)?,
        ))
    }

    /// Creates the node from a fully validated deflicker effect.
    pub const fn from_effect(input: TextureId, effect: DeflickerEffect) -> Self {
        Self {
            inner: UnaryEffectNode::new(input, effect),
        }
    }
}

impl GraphNode for DeflickerNode {
    type Output = TextureId;
    type Error = EffectError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.inner.attach(graph)
    }
}

/// A direct graph node for a caller-provided unary WGSL effect.
pub struct ShaderNode {
    inner: UnaryEffectNode<ShaderEffect>,
}

impl ShaderNode {
    /// Creates a graph node for a shader using MotionForge's standard image bindings.
    pub fn new(input: TextureId, effect: ShaderEffect) -> Self {
        Self {
            inner: UnaryEffectNode::new(input, effect),
        }
    }
}

impl GraphNode for ShaderNode {
    type Output = TextureId;
    type Error = EffectError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.inner.attach(graph)
    }
}

/// A direct graph node for an explicit transfer-function and alpha conversion.
pub struct ColorConversionNode {
    input: TextureId,
    config: ColorConversion,
}

impl ColorConversionNode {
    /// Creates a graph node for the supplied color and alpha conversion contract.
    pub const fn new(input: TextureId, config: ColorConversion) -> Self {
        Self { input, config }
    }
}

impl GraphNode for ColorConversionNode {
    type Output = TextureId;
    type Error = motionforge_gpu::GraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.config.add_to_graph(graph, self.input)
    }
}

impl GraphNode for EffectChainNode {
    type Output = TextureId;
    type Error = EffectError;

    fn attach(mut self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.effects.build(graph, self.input)
    }
}

impl BlendNode {
    /// Creates a blend node from two graph textures and a validated blend configuration.
    pub const fn new(background: TextureId, foreground: TextureId, config: Blend) -> Self {
        Self {
            background,
            foreground,
            mask: None,
            config,
        }
    }

    /// Adds an RGBA8 mask that controls the foreground contribution.
    pub const fn with_mask(mut self, mask: TextureId) -> Self {
        self.mask = Some(mask);
        self
    }
}

impl GraphNode for BlendNode {
    type Output = TextureId;
    type Error = EffectError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        let mut effect = BlendEffect::new(self.config);
        let mut context = EffectContext::new(graph);
        match self.mask {
            Some(mask) => {
                effect.build_layers_with_mask(&mut context, self.background, self.foreground, mask)
            }
            None => effect.build_layers(&mut context, self.background, self.foreground),
        }
    }
}
