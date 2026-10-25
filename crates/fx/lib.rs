//! Backend-neutral temporal effects and heterogeneous effect-chain composition.
//!
//! Effects build graph operations. They do not own a GPU device and never submit commands.

use motionforge_algorithms::{
    AffineWarp, BLEND_WGSL, BRIGHTNESS_CONTRAST_WGSL, BilinearTranslationWarp, Blend,
    BrightnessContrast, COLOR_GRADE_LUT_WGSL, COLOR_GRADE_WGSL, CURVES_WGSL, ColorGrade, Curves,
    Deflicker, EXPOSURE_WGSL, Exposure, FlareAnimation, FlareElement, FlareFrame, FlareOcclusion,
    FlareOcclusionChannel, FlareOutput, FrameInterpolation, GAMMA_WGSL, Gamma, GaussianBlur,
    HUE_ROTATE_WGSL, HueRotate, INTERPOLATE_WGSL, LENS_FLARE_MULTI_CONFIDENCE_WGSL,
    LENS_FLARE_MULTI_OCCLUDED_WGSL, LENS_FLARE_MULTI_WGSL, LENS_FLARE_WGSL, LEVELS_WGSL,
    LIFT_GAMMA_GAIN_WGSL, LUT3D_WGSL, LensFlare, Levels, LiftGammaGain, Lut3d, ProjectiveWarp,
    ROLLING_SHUTTER_WGSL, RollingShutterCorrection, SATURATION_WGSL, SHARPEN_WGSL, Saturation,
    Sharpen, Sobel, SourceConfidenceReduction, StabilizationTransform, TEMPORAL_BLEND_WGSL,
    TEMPORAL_DENOISE_WGSL, TemporalBlend, TemporalDenoise, TransferFunction, TranslationWarp,
    VIBRANCE_WGSL, Vibrance, WHITE_BALANCE_WGSL, WhiteBalance,
};
use motionforge_core::{
    DiscontinuityPolicy, PixelFormat, ResourceDimension, TemporalRequirements, TextureDesc,
    TextureUsage,
};
use motionforge_gpu::{ComputePass, GraphError, RenderGraph, ShaderId, TextureId};

mod color;
mod compositing;
mod temporal;

pub use color::*;
pub use compositing::BlendEffect;
pub use temporal::{FrameInterpolationEffect, TemporalBlendEffect, TemporalDenoiseEffect};

/// Applies one validated camera-motion correction through the affine warp contract.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StabilizationEffect {
    /// Per-frame correction and crop policy.
    pub transform: StabilizationTransform,
}

impl StabilizationEffect {
    /// Creates a stabilization effect for one frame in a host-controlled sequence.
    pub const fn new(transform: StabilizationTransform) -> Self {
        Self { transform }
    }
}

impl EffectNode for StabilizationEffect {
    fn reset(&mut self) {}

    fn build(
        &mut self,
        context: &mut EffectContext<'_>,
        input: TextureId,
    ) -> Result<TextureId, EffectError> {
        self.transform
            .add_to_graph(context.graph, input)
            .map_err(EffectError::from)
    }
}

/// Corrects a linear rolling-shutter displacement across image rows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RollingShutterEffect {
    /// Per-row displacement model.
    pub config: RollingShutterCorrection,
}

impl RollingShutterEffect {
    /// Creates a rolling-shutter correction effect.
    pub const fn new(config: RollingShutterCorrection) -> Self {
        Self { config }
    }
}

impl EffectNode for RollingShutterEffect {
    fn reset(&mut self) {}

    fn build(
        &mut self,
        context: &mut EffectContext<'_>,
        input: TextureId,
    ) -> Result<TextureId, EffectError> {
        let extent = context
            .graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?
            .extent;
        context.add_shader(
            "motionforge.warp.rolling-shutter",
            "motionforge.warp.rolling-shutter",
            ROLLING_SHUTTER_WGSL,
            input,
            self.config.parameters(extent),
            [16, 16, 1],
        )
    }
}

/// A typed procedural lens-flare effect for the portable graph contract.
#[derive(Clone, Debug, PartialEq)]
pub struct LensFlareEffect {
    /// Declarative flare configuration.
    pub flare: LensFlare,
    animation: Option<FlareAnimation>,
    frame: FlareFrame,
    occlusion: Option<FlareOcclusionBinding>,
    source_confidence: Option<FlareSourceConfidenceBinding>,
}

/// A graph-local external matte binding for a lens-flare effect.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlareOcclusionBinding {
    /// Graph-local RGBA8 matte texture.
    pub texture: TextureId,
    /// Matte interpretation policy.
    pub policy: FlareOcclusion,
}

/// A graph-local luminance confidence map used to modulate each flare source independently.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlareSourceConfidenceBinding {
    /// RGBA32Float confidence map produced by [`LuminanceSourceExtraction`](motionforge_algorithms::LuminanceSourceExtraction).
    pub texture: TextureId,
    /// GPU reduction policy applied at each configured source position.
    pub reduction: SourceConfidenceReduction,
}

impl LensFlareEffect {
    /// Creates a lens-flare effect from a validated scene.
    pub const fn new(flare: LensFlare) -> Self {
        Self {
            flare,
            animation: None,
            frame: FlareFrame {
                index: 0,
                timestamp: 0.0,
            },
            occlusion: None,
            source_confidence: None,
        }
    }

    /// Enables deterministic animation evaluated for each graph build.
    pub const fn with_animation(mut self, animation: FlareAnimation) -> Self {
        self.animation = Some(animation);
        self
    }

    /// Selects the frame metadata used by the configured animation.
    pub const fn at_frame(mut self, frame: FlareFrame) -> Self {
        self.frame = frame;
        self
    }

    /// Attaches a graph-local RGBA8 occlusion matte to the effect.
    pub const fn with_occlusion_texture(
        mut self,
        texture: TextureId,
        policy: FlareOcclusion,
    ) -> Self {
        self.occlusion = Some(FlareOcclusionBinding { texture, policy });
        self
    }

    /// Attaches a graph-local source-confidence map for per-source visibility reduction.
    pub const fn with_source_confidence_texture(
        mut self,
        texture: TextureId,
        reduction: SourceConfidenceReduction,
    ) -> Self {
        self.source_confidence = Some(FlareSourceConfidenceBinding { texture, reduction });
        self
    }
}

impl EffectNode for LensFlareEffect {
    fn reset(&mut self) {}

    fn build(
        &mut self,
        context: &mut EffectContext<'_>,
        input: TextureId,
    ) -> Result<TextureId, EffectError> {
        let flare = self
            .animation
            .map(|animation| self.flare.animated(animation, self.frame));
        let flare = flare.as_ref().unwrap_or(&self.flare);
        let multi_source = flare.sources().len() > 1;
        if self.occlusion.is_some() && self.source_confidence.is_some() {
            return Err(EffectError::ConflictingOcclusionInputs);
        }
        let confidence_visibility = self.source_confidence.map(|binding| {
            binding
                .reduction
                .add_to_graph(context.graph, binding.texture, flare.source_set())
        });
        let confidence_visibility = match confidence_visibility {
            Some(Ok(texture)) => Some(texture),
            Some(Err(error)) => return Err(error.into()),
            None => None,
        };
        let multi_source = multi_source || confidence_visibility.is_some();
        let source = flare.source();
        let mut parameters = Vec::with_capacity(if multi_source { 41 } else { 33 } * 16);
        let header = if let (true, Some(binding)) = (multi_source, self.occlusion) {
            let policy = binding.policy;
            [
                flare.sources().len() as f32,
                policy.threshold,
                matches!(policy.channel, FlareOcclusionChannel::Alpha) as u8 as f32
                    + (flare.output() != FlareOutput::Rgba8) as u8 as f32 * 2.0,
                (policy.threshold + policy.softness).min(1.0),
            ]
        } else if multi_source {
            [
                flare.sources().len() as f32,
                (flare.output() != FlareOutput::Rgba8) as u8 as f32,
                0.0,
                0.0,
            ]
        } else {
            [
                source.x,
                self.occlusion
                    .map(|binding| {
                        matches!(binding.policy.channel, FlareOcclusionChannel::Alpha) as u8 as f32
                    })
                    .unwrap_or(0.0),
                0.0,
                (flare.output() != FlareOutput::Rgba8) as u8 as f32,
            ]
        };
        push_vec4(&mut parameters, header);
        if multi_source {
            for source in flare.sources().iter().copied() {
                push_vec4(&mut parameters, [source.x, source.y, 0.0, 0.0]);
            }
            for _ in flare.sources().len()..8 {
                push_vec4(&mut parameters, [0.0; 4]);
            }
        }
        if !multi_source && let Some(binding) = self.occlusion {
            push_vec4(
                &mut parameters,
                [
                    binding.policy.threshold,
                    (binding.policy.threshold + binding.policy.softness).min(1.0),
                    0.0,
                    0.0,
                ],
            );
        }
        for element in flare.elements().iter().take(8) {
            let (metadata, values, color) = match *element {
                FlareElement::Glow {
                    radius,
                    intensity,
                    color,
                } => ([0.0, 0.0, radius, 0.0], [0.0, 0.0, 0.0, intensity], color),
                FlareElement::Halo {
                    inner_radius,
                    outer_radius,
                    intensity,
                    color,
                } => (
                    [1.0, 0.0, outer_radius, 0.0],
                    [inner_radius, outer_radius, intensity, 0.0],
                    color,
                ),
                FlareElement::Ring {
                    radius,
                    thickness,
                    intensity,
                    color,
                } => (
                    [2.0, 0.0, radius, 0.0],
                    [radius, thickness, intensity, 0.0],
                    color,
                ),
                FlareElement::Streak {
                    length,
                    width,
                    rotation,
                    intensity,
                    color,
                } => (
                    [3.0, 0.0, 0.0, rotation],
                    [length, width, 0.0, intensity],
                    color,
                ),
                FlareElement::Ghost {
                    offset,
                    radius,
                    intensity,
                    color,
                } => (
                    [4.0, offset, radius, 0.0],
                    [0.0, 0.0, 0.0, intensity],
                    color,
                ),
                FlareElement::Iris {
                    radius,
                    softness,
                    blades,
                    intensity,
                    color,
                } => (
                    [5.0, 0.0, radius, 0.0],
                    [0.0, softness, blades as f32, intensity],
                    color,
                ),
                FlareElement::Starburst {
                    radius,
                    rays,
                    rotation,
                    intensity,
                    color,
                } => (
                    [6.0, 0.0, radius, rotation],
                    [0.0, rays as f32, 0.0, intensity],
                    color,
                ),
            };
            push_vec4(&mut parameters, metadata);
            push_vec4(&mut parameters, values);
            push_vec4(&mut parameters, [color.r, color.g, color.b, 1.0]);
            push_vec4(&mut parameters, [0.0; 4]);
        }
        for _ in flare.elements().len().min(8)..8 {
            push_vec4(&mut parameters, [-1.0, 0.0, 0.0, 0.0]);
            push_vec4(&mut parameters, [0.0; 4]);
            push_vec4(&mut parameters, [0.0; 4]);
            push_vec4(&mut parameters, [0.0; 4]);
        }
        let mut pass = ShaderPass::new(
            if multi_source && self.occlusion.is_some() {
                "motionforge.lens_flare.multi.occluded"
            } else if multi_source && confidence_visibility.is_some() {
                "motionforge.lens_flare.multi.confidence"
            } else if multi_source {
                "motionforge.lens_flare.multi"
            } else {
                "motionforge.lens_flare"
            },
            if multi_source && self.occlusion.is_some() {
                "motionforge.lens_flare.multi.occluded"
            } else if multi_source && confidence_visibility.is_some() {
                "motionforge.lens_flare.multi.confidence"
            } else if multi_source {
                "motionforge.lens_flare.multi"
            } else if self.occlusion.is_some() {
                "motionforge.lens_flare.occluded"
            } else {
                "motionforge.lens_flare"
            },
            if multi_source && self.occlusion.is_some() {
                LENS_FLARE_MULTI_OCCLUDED_WGSL
            } else if multi_source && confidence_visibility.is_some() {
                LENS_FLARE_MULTI_CONFIDENCE_WGSL
            } else if multi_source {
                LENS_FLARE_MULTI_WGSL
            } else if self.occlusion.is_some() {
                motionforge_algorithms::LENS_FLARE_OCCLUDED_WGSL
            } else {
                LENS_FLARE_WGSL
            },
            input,
            parameters,
            DispatchShape::new([16, 16, 1])?,
        );
        if let Some(binding) = self.occlusion {
            pass = pass.with_sampled(binding.texture);
        }
        if let Some(texture) = confidence_visibility {
            pass = pass.with_sampled(texture);
        }
        context.add_shader_pass_with_output_format(pass, flare.output().pixel_format())
    }
}

fn push_vec4(parameters: &mut Vec<u8>, value: [f32; 4]) {
    parameters.extend(value.into_iter().flat_map(f32::to_ne_bytes));
}

/// Errors returned while building an effect graph.
#[derive(Debug, PartialEq, Eq)]
pub enum EffectError {
    /// The effect requested an invalid graph operation.
    Graph(GraphError),
    /// A compute effect used a zero workgroup dimension.
    ZeroWorkgroupSize,
    /// A compute effect did not provide a uniform parameter payload.
    MissingParameters { shader: String },
    /// An effect configuration failed validation.
    InvalidParameters(String),
    /// A temporal effect was built without a history texture.
    MissingHistory,
    /// The effect received both a matte and a source-confidence map.
    ConflictingOcclusionInputs,
    /// A temporal history texture does not match the current frame resource.
    HistoryMismatch {
        /// Descriptor required by the current frame.
        expected: TextureDesc,
        /// Descriptor supplied as history.
        actual: TextureDesc,
    },
}

impl std::fmt::Display for EffectError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Graph(error) => write!(formatter, "effect graph error: {error}"),
            Self::ZeroWorkgroupSize => {
                formatter.write_str("effect workgroup size must be non-zero")
            }
            Self::MissingParameters { shader } => {
                write!(formatter, "effect {shader:?} did not provide parameters")
            }
            Self::InvalidParameters(error) => {
                write!(formatter, "invalid effect parameters: {error}")
            }
            Self::MissingHistory => formatter.write_str("effect requires a bound history texture"),
            Self::ConflictingOcclusionInputs => formatter.write_str(
                "lens flares cannot combine an external matte with a source-confidence map",
            ),
            Self::HistoryMismatch { expected, actual } => write!(
                formatter,
                "temporal history descriptor {actual:?} does not match current frame {expected:?}"
            ),
        }
    }
}

impl std::error::Error for EffectError {}

impl From<GraphError> for EffectError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
}

/// Describes the local workgroup dimensions for a portable compute effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchShape {
    workgroup_size: [u32; 3],
}

/// Describes a portable WGSL compute pass and its sampled resources.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderPass {
    /// Human-readable graph label.
    pub label: String,
    /// Logical shader identity.
    pub shader: String,
    /// WGSL source registered in the render plan.
    pub source: String,
    /// Primary input texture.
    pub input: TextureId,
    /// Additional sampled textures, in binding order after the primary input.
    ///
    /// The stock wgpu backend supports up to four additional 2D resources per pass, or one
    /// additional 3D resource for a 2D-input LUT pass. Other backends may support more.
    pub sampled: Vec<TextureId>,
    /// Uniform payload consumed by the shader.
    pub parameters: Vec<u8>,
    /// Local workgroup dimensions.
    pub shape: DispatchShape,
}

impl ShaderPass {
    /// Creates a unary portable shader pass.
    pub fn new(
        label: impl Into<String>,
        shader: impl Into<String>,
        source: impl Into<String>,
        input: TextureId,
        parameters: Vec<u8>,
        shape: DispatchShape,
    ) -> Self {
        let label = label.into();
        let shader = shader.into();
        Self {
            label,
            shader,
            source: source.into(),
            input,
            sampled: Vec::new(),
            parameters,
            shape,
        }
    }

    /// Appends one auxiliary sampled texture to the pass.
    pub fn with_sampled(mut self, texture: TextureId) -> Self {
        self.sampled.push(texture);
        self
    }
}

impl DispatchShape {
    /// Creates a dispatch shape after rejecting zero-sized workgroups.
    pub fn new(workgroup_size: [u32; 3]) -> Result<Self, EffectError> {
        if workgroup_size.contains(&0) {
            return Err(EffectError::ZeroWorkgroupSize);
        }
        Ok(Self { workgroup_size })
    }

    /// Returns the local workgroup dimensions.
    pub const fn workgroup_size(self) -> [u32; 3] {
        self.workgroup_size
    }

    /// Calculates dispatch counts that cover an extent without out-of-bounds assumptions.
    pub const fn workgroups(self, extent: motionforge_core::Extent) -> [u32; 3] {
        [
            extent.width.div_ceil(self.workgroup_size[0]),
            extent.height.div_ceil(self.workgroup_size[1]),
            extent.depth.div_ceil(self.workgroup_size[2]),
        ]
    }
}

/// Restricted graph-building context for portable effects.
pub struct EffectContext<'a> {
    graph: &'a mut RenderGraph,
    history: Option<TextureId>,
}

impl<'a> EffectContext<'a> {
    /// Wraps a graph while an effect chain is being built.
    pub fn new(graph: &'a mut RenderGraph) -> Self {
        Self {
            graph,
            history: None,
        }
    }

    /// Associates a persistent history resource with effects built in this context.
    pub fn with_history_texture(mut self, history: TextureId) -> Self {
        self.history = Some(history);
        self
    }

    /// Returns the history resource bound to this effect context, if any.
    pub fn history_texture(&self) -> Option<TextureId> {
        self.history
    }

    /// Adds a unary WGSL compute pass and creates an output texture matching the input.
    pub fn add_shader(
        &mut self,
        label: impl Into<String>,
        shader: impl Into<String>,
        source: impl Into<String>,
        input: TextureId,
        parameters: Vec<u8>,
        workgroup_size: [u32; 3],
    ) -> Result<TextureId, EffectError> {
        let shape = DispatchShape::new(workgroup_size)?;
        self.add_shader_with_shape(label, shader, source, input, parameters, shape)
    }

    /// Adds a unary WGSL compute pass using an explicit spatial dispatch shape.
    pub fn add_shader_with_shape(
        &mut self,
        label: impl Into<String>,
        shader: impl Into<String>,
        source: impl Into<String>,
        input: TextureId,
        parameters: Vec<u8>,
        shape: DispatchShape,
    ) -> Result<TextureId, EffectError> {
        self.add_shader_pass(ShaderPass::new(
            label, shader, source, input, parameters, shape,
        ))
    }

    /// Adds a portable shader pass with an explicitly selected output storage format.
    pub fn add_shader_pass_with_output_format(
        &mut self,
        pass: ShaderPass,
        output_format: PixelFormat,
    ) -> Result<TextureId, EffectError> {
        let input_desc = self
            .graph
            .texture_desc(pass.input)
            .ok_or(GraphError::UnknownTexture {
                texture: pass.input,
            })?;
        self.add_shader_with_resources_and_output(
            pass,
            Some(TextureDesc {
                format: output_format,
                usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
                ..input_desc
            }),
            input_desc.extent,
        )
    }

    /// Adds a portable shader pass with an explicit output descriptor and dispatch extent.
    ///
    /// This is intended for graph-local reduction passes whose output shape differs from the
    /// primary image, such as one visibility value per temporal source.
    pub fn add_shader_pass_with_output_desc(
        &mut self,
        pass: ShaderPass,
        output_desc: TextureDesc,
        dispatch_extent: motionforge_core::Extent,
    ) -> Result<TextureId, EffectError> {
        self.add_shader_with_resources_and_output(pass, Some(output_desc), dispatch_extent)
    }

    /// Adds a portable shader pass with explicit sampled resources.
    pub fn add_shader_pass(&mut self, pass: ShaderPass) -> Result<TextureId, EffectError> {
        let input_desc = self
            .graph
            .texture_desc(pass.input)
            .ok_or(GraphError::UnknownTexture {
                texture: pass.input,
            })?;
        self.add_shader_with_resources_and_output(pass, None, input_desc.extent)
    }

    fn add_shader_with_resources_and_output(
        &mut self,
        pass: ShaderPass,
        requested_output: Option<TextureDesc>,
        dispatch_extent: motionforge_core::Extent,
    ) -> Result<TextureId, EffectError> {
        let shader = ShaderId::new(pass.shader);
        if pass.parameters.is_empty() {
            return Err(EffectError::MissingParameters {
                shader: shader.as_str().to_owned(),
            });
        }
        let input_desc = self
            .graph
            .texture_desc(pass.input)
            .ok_or(GraphError::UnknownTexture {
                texture: pass.input,
            })?;
        if input_desc.dimension == ResourceDimension::D1 {
            return Err(GraphError::UnsupportedTextureFormat {
                texture: pass.input,
            }
            .into());
        }
        for texture in &pass.sampled {
            let descriptor = self
                .graph
                .texture_desc(*texture)
                .ok_or(GraphError::UnknownTexture { texture: *texture })?;
            if descriptor.dimension != ResourceDimension::D2
                && descriptor.dimension != ResourceDimension::D3
            {
                return Err(GraphError::UnsupportedTextureFormat { texture: *texture }.into());
            }
        }
        let output_texture = requested_output.unwrap_or(TextureDesc {
            format: input_desc.format,
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ..input_desc
        });
        if output_texture.dimension == ResourceDimension::D1
            || !output_texture
                .usage
                .contains(TextureUsage::SAMPLED | TextureUsage::STORAGE)
        {
            return Err(GraphError::UnsupportedTextureFormat {
                texture: pass.input,
            }
            .into());
        }
        let output = match self.graph.image_desc(pass.input).cloned() {
            Some(mut image) => {
                image.texture = output_texture;
                self.graph.create_image(image)?
            }
            None => self.graph.create_texture(output_texture)?,
        };
        self.graph.register_wgsl(shader.clone(), pass.source)?;
        self.graph.add_compute_pass(ComputePass {
            label: pass.label,
            shader,
            reads: std::iter::once(pass.input).chain(pass.sampled).collect(),
            writes: vec![output],
            workgroups: pass.shape.workgroups(dispatch_extent),
            parameters: pass.parameters,
        })?;
        Ok(output)
    }
}

/// An object-safe effect that transforms one logical texture into another graph resource.
pub trait EffectNode {
    /// Resets temporal state before a new independent stream is processed.
    fn reset(&mut self);

    /// Returns the temporal scheduling contract for this effect.
    fn temporal_requirements(&self) -> TemporalRequirements {
        TemporalRequirements::default()
    }

    /// Adds this effect's operations to a graph.
    fn build(
        &mut self,
        context: &mut EffectContext<'_>,
        input: TextureId,
    ) -> Result<TextureId, EffectError>;
}

/// A sequential heterogeneous chain of effect nodes.
#[derive(Default)]
pub struct EffectChain {
    effects: Vec<Box<dyn EffectNode>>,
}

impl EffectChain {
    /// Creates an empty effect chain.
    pub const fn new() -> Self {
        Self {
            effects: Vec::new(),
        }
    }

    /// Appends an effect and returns the updated chain.
    pub fn push<E: EffectNode + 'static>(&mut self, effect: E) -> &mut Self {
        self.effects.push(Box::new(effect));
        self
    }

    /// Returns the number of effects in the chain.
    pub fn len(&self) -> usize {
        self.effects.len()
    }

    /// Returns whether the chain contains no effects.
    pub fn is_empty(&self) -> bool {
        self.effects.is_empty()
    }

    /// Returns the combined scheduling contract of all effects in order.
    pub fn temporal_requirements(&self) -> TemporalRequirements {
        self.effects
            .iter()
            .fold(TemporalRequirements::default(), |total, effect| {
                total.combine(effect.temporal_requirements())
            })
    }

    /// Resets every effect's temporal state.
    pub fn reset(&mut self) {
        for effect in &mut self.effects {
            effect.reset();
        }
    }

    /// Builds all effect passes in order and returns the final output resource.
    pub fn build(
        &mut self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, EffectError> {
        self.build_internal(graph, input, None)
    }

    /// Builds all effect passes with a persistent history resource available to temporal effects.
    pub fn build_with_history(
        &mut self,
        graph: &mut RenderGraph,
        input: TextureId,
        history: TextureId,
    ) -> Result<TextureId, EffectError> {
        self.build_internal(graph, input, Some(history))
    }

    fn build_internal(
        &mut self,
        graph: &mut RenderGraph,
        input: TextureId,
        history: Option<TextureId>,
    ) -> Result<TextureId, EffectError> {
        let mut context = EffectContext::new(graph);
        context.history = history;
        let mut current = input;
        for effect in &mut self.effects {
            current = effect.build(&mut context, current)?;
        }
        Ok(current)
    }
}

/// A Gaussian blur effect backed by the reusable algorithm implementation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianBlurEffect {
    /// Blur kernel configuration.
    pub config: GaussianBlur,
}

impl GaussianBlurEffect {
    /// Creates a Gaussian blur effect.
    pub const fn new(config: GaussianBlur) -> Self {
        Self { config }
    }
}

impl EffectNode for GaussianBlurEffect {
    fn reset(&mut self) {}

    fn build(
        &mut self,
        context: &mut EffectContext<'_>,
        input: TextureId,
    ) -> Result<TextureId, EffectError> {
        self.config
            .add_to_graph(context.graph, input)
            .map_err(EffectError::from)
    }
}

/// A single-pass Sobel edge-gradient effect.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SobelEffect;

impl EffectNode for SobelEffect {
    fn reset(&mut self) {}

    fn build(
        &mut self,
        context: &mut EffectContext<'_>,
        input: TextureId,
    ) -> Result<TextureId, EffectError> {
        Sobel
            .add_to_graph(context.graph, input)
            .map_err(EffectError::from)
    }
}

/// A translation warp effect with transparent black outside the input bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TranslationWarpEffect {
    /// Integer input sampling offset.
    pub config: TranslationWarp,
}

impl TranslationWarpEffect {
    /// Creates a translation warp effect.
    pub const fn new(config: TranslationWarp) -> Self {
        Self { config }
    }
}

impl EffectNode for TranslationWarpEffect {
    fn reset(&mut self) {}

    fn build(
        &mut self,
        context: &mut EffectContext<'_>,
        input: TextureId,
    ) -> Result<TextureId, EffectError> {
        self.config
            .add_to_graph(context.graph, input)
            .map_err(EffectError::from)
    }
}

/// A subpixel translation warp effect using bilinear sampling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BilinearTranslationWarpEffect {
    /// Subpixel translation configuration.
    pub config: BilinearTranslationWarp,
}

impl BilinearTranslationWarpEffect {
    /// Creates a bilinear translation warp effect.
    pub const fn new(config: BilinearTranslationWarp) -> Self {
        Self { config }
    }
}

impl EffectNode for BilinearTranslationWarpEffect {
    fn reset(&mut self) {}

    fn build(
        &mut self,
        context: &mut EffectContext<'_>,
        input: TextureId,
    ) -> Result<TextureId, EffectError> {
        self.config
            .add_to_graph(context.graph, input)
            .map_err(EffectError::from)
    }
}

/// An affine warp effect using bilinear sampling and transparent black borders.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AffineWarpEffect {
    /// Output-to-input affine transform.
    pub config: AffineWarp,
}

/// A projective warp effect using bilinear sampling and transparent black borders.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjectiveWarpEffect {
    /// Output-to-input homography transform.
    pub config: ProjectiveWarp,
}

impl ProjectiveWarpEffect {
    /// Creates a projective warp effect.
    pub const fn new(config: ProjectiveWarp) -> Self {
        Self { config }
    }
}

impl EffectNode for ProjectiveWarpEffect {
    fn reset(&mut self) {}

    fn build(
        &mut self,
        context: &mut EffectContext<'_>,
        input: TextureId,
    ) -> Result<TextureId, EffectError> {
        self.config
            .add_to_graph(context.graph, input)
            .map_err(EffectError::from)
    }
}

impl AffineWarpEffect {
    /// Creates an affine warp effect.
    pub const fn new(config: AffineWarp) -> Self {
        Self { config }
    }
}

impl EffectNode for AffineWarpEffect {
    fn reset(&mut self) {}

    fn build(
        &mut self,
        context: &mut EffectContext<'_>,
        input: TextureId,
    ) -> Result<TextureId, EffectError> {
        self.config
            .add_to_graph(context.graph, input)
            .map_err(EffectError::from)
    }
}

/// A portable unary WGSL effect using the standard MotionForge compute binding contract.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderEffect {
    shader: String,
    source: String,
    parameters: Vec<u8>,
    workgroup_size: [u32; 3],
}

impl ShaderEffect {
    /// Creates a custom effect identified by a stable shader name and WGSL source.
    pub fn new(shader: impl Into<String>, source: impl Into<String>) -> Self {
        Self {
            shader: shader.into(),
            source: source.into(),
            parameters: Vec::new(),
            workgroup_size: [16, 16, 1],
        }
    }

    /// Supplies the uniform payload consumed by the shader's parameter binding.
    pub fn with_parameters(mut self, parameters: Vec<u8>) -> Self {
        self.parameters = parameters;
        self
    }

    /// Sets the shader workgroup dimensions used to calculate dispatch counts.
    pub const fn with_workgroup_size(mut self, workgroup_size: [u32; 3]) -> Self {
        self.workgroup_size = workgroup_size;
        self
    }

    /// Sets the spatial dispatch shape used by this custom effect.
    pub const fn with_dispatch_shape(mut self, shape: DispatchShape) -> Self {
        self.workgroup_size = shape.workgroup_size();
        self
    }
}

impl EffectNode for ShaderEffect {
    fn reset(&mut self) {}

    fn build(
        &mut self,
        context: &mut EffectContext<'_>,
        input: TextureId,
    ) -> Result<TextureId, EffectError> {
        context.add_shader(
            self.shader.clone(),
            self.shader.clone(),
            self.source.clone(),
            input,
            self.parameters.clone(),
            self.workgroup_size,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use motionforge_algorithms::{BlendMode, FlareOutput};
    use motionforge_core::{DiscontinuityPolicy, TextureDesc, TextureUsage};

    struct TemporalTestEffect(TemporalRequirements);

    impl EffectNode for TemporalTestEffect {
        fn reset(&mut self) {}

        fn temporal_requirements(&self) -> TemporalRequirements {
            self.0
        }

        fn build(
            &mut self,
            _context: &mut EffectContext<'_>,
            input: TextureId,
        ) -> Result<TextureId, EffectError> {
            Ok(input)
        }
    }

    #[test]
    fn chain_builds_heterogeneous_effect_storage() {
        let mut chain = EffectChain::new();
        chain.push(GaussianBlurEffect::new(GaussianBlur::new(1, 1.0).unwrap()));
        chain.push(SobelEffect);
        assert_eq!(chain.len(), 2);

        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                16,
                16,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let output = chain.build(&mut graph, input).unwrap();
        let plan = graph.finish().unwrap();

        assert_eq!(plan.passes().len(), 3);
        assert_eq!(plan.textures().last().unwrap().id, output);
    }

    #[test]
    fn chain_exposes_combined_temporal_requirements() {
        let mut chain = EffectChain::new();
        chain.push(TemporalTestEffect(TemporalRequirements::new(
            2,
            0,
            1,
            DiscontinuityPolicy::HoldLast,
        )));
        chain.push(TemporalTestEffect(TemporalRequirements::new(
            4,
            3,
            2,
            DiscontinuityPolicy::Reject,
        )));
        assert_eq!(
            chain.temporal_requirements(),
            TemporalRequirements::new(4, 3, 3, DiscontinuityPolicy::Reject)
        );
    }

    #[test]
    fn translation_warp_effect_builds_a_graph_pass() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                16,
                16,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let mut effect = TranslationWarpEffect::new(TranslationWarp::new(1, -1));
        let output = effect
            .build(&mut EffectContext::new(&mut graph), input)
            .unwrap();
        let plan = graph.finish().unwrap();

        assert_eq!(plan.passes().len(), 1);
        assert_eq!(plan.textures().last().unwrap().id, output);
    }

    #[test]
    fn bilinear_translation_warp_effect_builds_a_graph_pass() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                16,
                16,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let mut effect =
            BilinearTranslationWarpEffect::new(BilinearTranslationWarp::new(0.5, -0.25));
        let output = effect
            .build(&mut EffectContext::new(&mut graph), input)
            .unwrap();
        let plan = graph.finish().unwrap();

        assert_eq!(plan.passes().len(), 1);
        assert_eq!(plan.textures().last().unwrap().id, output);
    }

    #[test]
    fn affine_warp_effect_builds_a_graph_pass() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                16,
                16,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let mut effect = AffineWarpEffect::new(AffineWarp::identity());
        let output = effect
            .build(&mut EffectContext::new(&mut graph), input)
            .unwrap();
        let plan = graph.finish().unwrap();

        assert_eq!(plan.passes().len(), 1);
        assert_eq!(plan.textures().last().unwrap().id, output);
    }

    #[test]
    fn lens_flare_effect_declares_a_portable_shader_pass() {
        let flare = LensFlare::new(
            motionforge_algorithms::FlareSource::new(0.65, 0.35).unwrap(),
            vec![
                FlareElement::Glow {
                    radius: 0.15,
                    intensity: 0.8,
                    color: motionforge_algorithms::FlareColor::WARM_WHITE,
                },
                FlareElement::Halo {
                    inner_radius: 0.18,
                    outer_radius: 0.24,
                    intensity: 0.3,
                    color: motionforge_algorithms::FlareColor::WARM_WHITE,
                },
            ],
        )
        .unwrap();
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                17,
                9,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let mut effect = LensFlareEffect::new(flare);
        let output = effect
            .build(&mut EffectContext::new(&mut graph), input)
            .unwrap();
        let plan = graph.finish().unwrap();

        assert_eq!(plan.passes().len(), 1);
        assert_eq!(
            plan.shader_source(&ShaderId::new("motionforge.lens_flare")),
            Some(LENS_FLARE_WGSL)
        );
        assert!(matches!(
            &plan.passes()[0],
            motionforge_gpu::Pass::Compute(ComputePass { reads, writes, parameters, .. })
                if reads == &vec![input] && writes == &vec![output] && parameters.len() == 528
        ));
    }

    #[test]
    fn lens_flare_batches_multiple_sources_in_one_graph_pass() {
        let flare = LensFlare::new(
            motionforge_algorithms::FlareSource::new(0.5, 0.5).unwrap(),
            vec![FlareElement::Glow {
                radius: 0.2,
                intensity: 0.5,
                color: motionforge_algorithms::FlareColor::WARM_WHITE,
            }],
        )
        .unwrap()
        .with_sources(
            motionforge_algorithms::FlareSourceSet::new(vec![
                motionforge_algorithms::FlareSource::new(0.25, 0.25).unwrap(),
                motionforge_algorithms::FlareSource::new(0.75, 0.75).unwrap(),
            ])
            .unwrap(),
        );
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                17,
                9,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let mut effect = LensFlareEffect::new(flare);
        let output = effect
            .build(&mut EffectContext::new(&mut graph), input)
            .unwrap();
        let plan = graph.finish().unwrap();

        assert_eq!(plan.passes().len(), 1);
        assert_eq!(
            plan.shader_source(&ShaderId::new("motionforge.lens_flare.multi")),
            Some(LENS_FLARE_MULTI_WGSL)
        );
        assert!(matches!(
            &plan.passes()[0],
            motionforge_gpu::Pass::Compute(ComputePass { reads, writes, parameters, .. })
                if reads == &vec![input]
                    && writes == &vec![output]
                    && parameters.len() == 656
        ));
    }

    #[test]
    fn lens_flare_composes_multi_source_occlusion_in_one_render_pass() {
        let flare = LensFlare::new(
            motionforge_algorithms::FlareSource::new(0.5, 0.5).unwrap(),
            vec![FlareElement::Glow {
                radius: 0.2,
                intensity: 0.5,
                color: motionforge_algorithms::FlareColor::WARM_WHITE,
            }],
        )
        .unwrap()
        .with_sources(
            motionforge_algorithms::FlareSourceSet::new(vec![
                motionforge_algorithms::FlareSource::new(0.25, 0.25).unwrap(),
                motionforge_algorithms::FlareSource::new(0.75, 0.75).unwrap(),
            ])
            .unwrap(),
        );
        let policy = FlareOcclusion::new(0.5, 0.25, FlareOcclusionChannel::Luminance).unwrap();
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                17,
                9,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let matte = graph
            .import_texture(TextureDesc::rgba8_2d(
                17,
                9,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let mut effect = LensFlareEffect::new(flare).with_occlusion_texture(matte, policy);
        let output = effect
            .build(&mut EffectContext::new(&mut graph), input)
            .unwrap();
        let plan = graph.finish().unwrap();

        assert_eq!(plan.passes().len(), 1);
        assert_eq!(
            plan.shader_source(&ShaderId::new("motionforge.lens_flare.multi.occluded")),
            Some(LENS_FLARE_MULTI_OCCLUDED_WGSL)
        );
        assert!(matches!(
            &plan.passes()[0],
            motionforge_gpu::Pass::Compute(ComputePass { reads, writes, parameters, .. })
                if reads == &vec![input, matte]
                    && writes == &vec![output]
                    && parameters.len() == 656
        ));
    }

    #[test]
    fn lens_flare_reduces_source_confidence_before_multi_source_rendering() {
        let flare = LensFlare::new(
            motionforge_algorithms::FlareSource::new(0.5, 0.5).unwrap(),
            vec![FlareElement::Glow {
                radius: 0.2,
                intensity: 0.5,
                color: motionforge_algorithms::FlareColor::WARM_WHITE,
            }],
        )
        .unwrap()
        .with_sources(
            motionforge_algorithms::FlareSourceSet::new(vec![
                motionforge_algorithms::FlareSource::new(0.25, 0.25).unwrap(),
                motionforge_algorithms::FlareSource::new(0.75, 0.75).unwrap(),
            ])
            .unwrap(),
        );
        let reduction = SourceConfidenceReduction::new(0.5, 0.25).unwrap();
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                17,
                9,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let confidence = graph
            .import_texture(TextureDesc::rgba32_float_2d(17, 9, TextureUsage::SAMPLED))
            .unwrap();
        let mut effect =
            LensFlareEffect::new(flare).with_source_confidence_texture(confidence, reduction);
        let output = effect
            .build(&mut EffectContext::new(&mut graph), input)
            .unwrap();
        let plan = graph.finish().unwrap();

        assert_eq!(plan.passes().len(), 2);
        assert!(matches!(
            &plan.passes()[0],
            motionforge_gpu::Pass::Compute(ComputePass { reads, parameters, .. })
                if reads == &vec![confidence] && parameters.len() == 9 * 16
        ));
        assert!(matches!(
            &plan.passes()[1],
            motionforge_gpu::Pass::Compute(ComputePass { reads, writes, parameters, .. })
                if reads.len() == 2
                    && reads[0] == input
                    && writes == &vec![output]
                    && parameters.len() == 656
        ));
    }

    #[test]
    fn lens_flare_can_request_float_output_precision() {
        let flare = LensFlare::new(
            motionforge_algorithms::FlareSource::new(0.5, 0.5).unwrap(),
            vec![FlareElement::Glow {
                radius: 0.2,
                intensity: 2.0,
                color: motionforge_algorithms::FlareColor::WARM_WHITE,
            }],
        )
        .unwrap()
        .with_output(FlareOutput::Rgba32Float);
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                8,
                8,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let mut effect = LensFlareEffect::new(flare);
        let output = effect
            .build(&mut EffectContext::new(&mut graph), input)
            .unwrap();
        assert_eq!(
            graph.texture_desc(output).unwrap().format,
            PixelFormat::Rgba32Float
        );
    }

    #[test]
    fn lens_flare_animation_changes_only_the_declared_frame_payload() {
        let flare = LensFlare::new(
            motionforge_algorithms::FlareSource::new(0.5, 0.5).unwrap(),
            vec![FlareElement::Glow {
                radius: 0.2,
                intensity: 1.0,
                color: motionforge_algorithms::FlareColor::WARM_WHITE,
            }],
        )
        .unwrap();
        let animation = FlareAnimation::new(7).with_shimmer(0.4, 1.0).unwrap();

        let mut first_graph = RenderGraph::new();
        let first_input = first_graph
            .import_texture(TextureDesc::rgba8_2d(
                8,
                8,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let mut first_effect = LensFlareEffect::new(flare.clone())
            .with_animation(animation)
            .at_frame(FlareFrame::new(0, 0.0).unwrap());
        first_effect
            .build(&mut EffectContext::new(&mut first_graph), first_input)
            .unwrap();
        let first_plan = first_graph.finish().unwrap();

        let mut second_graph = RenderGraph::new();
        let second_input = second_graph
            .import_texture(TextureDesc::rgba8_2d(
                8,
                8,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let mut second_effect = LensFlareEffect::new(flare)
            .with_animation(animation)
            .at_frame(FlareFrame::new(0, 0.25).unwrap());
        second_effect
            .build(&mut EffectContext::new(&mut second_graph), second_input)
            .unwrap();
        let second_plan = second_graph.finish().unwrap();

        let parameters = |plan: &motionforge_gpu::RenderPlan| match &plan.passes()[0] {
            motionforge_gpu::Pass::Compute(pass) => pass.parameters.clone(),
            _ => panic!("lens flare animation must emit a compute pass"),
        };
        assert_ne!(parameters(&first_plan), parameters(&second_plan));
    }

    #[test]
    fn lens_flare_can_read_a_graph_local_occlusion_matte() {
        let flare = LensFlare::new(
            motionforge_algorithms::FlareSource::new(0.5, 0.5).unwrap(),
            vec![FlareElement::Glow {
                radius: 0.2,
                intensity: 1.0,
                color: motionforge_algorithms::FlareColor::WARM_WHITE,
            }],
        )
        .unwrap();
        let policy = FlareOcclusion::new(0.5, 0.25, FlareOcclusionChannel::Luminance).unwrap();
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                8,
                8,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let matte = graph
            .import_texture(TextureDesc::rgba8_2d(
                8,
                8,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let mut effect = LensFlareEffect::new(flare).with_occlusion_texture(matte, policy);
        let output = effect
            .build(&mut EffectContext::new(&mut graph), input)
            .unwrap();
        let plan = graph.finish().unwrap();

        assert_eq!(
            plan.shader_source(&ShaderId::new("motionforge.lens_flare.occluded")),
            Some(motionforge_algorithms::LENS_FLARE_OCCLUDED_WGSL)
        );
        assert!(matches!(
            &plan.passes()[0],
            motionforge_gpu::Pass::Compute(ComputePass { reads, writes, parameters, .. })
                if reads == &vec![input, matte]
                    && writes == &vec![output]
                    && parameters.len() == 544
        ));
    }

    #[test]
    fn projective_warp_effect_builds_a_graph_pass() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                16,
                16,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let mut effect = ProjectiveWarpEffect::new(ProjectiveWarp::identity());
        let output = effect
            .build(&mut EffectContext::new(&mut graph), input)
            .unwrap();
        let plan = graph.finish().unwrap();

        assert_eq!(plan.passes().len(), 1);
        assert_eq!(plan.textures().last().unwrap().id, output);
    }

    #[test]
    fn portable_shader_effect_preserves_semantic_image_metadata() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_image(motionforge_core::ImageDesc::rgba8_color(16, 16).unwrap())
            .unwrap();
        let mut effect = ShaderEffect::new(
            "metadata-preserving-test",
            "@compute @workgroup_size(1) fn main() {}",
        )
        .with_parameters(vec![1])
        .with_workgroup_size([1, 1, 1]);
        let output = effect
            .build(&mut EffectContext::new(&mut graph), input)
            .unwrap();
        let input_image = graph.image_desc(input).unwrap();
        let output_image = graph.image_desc(output).unwrap();
        assert_eq!(output_image.kind, input_image.kind);
        assert_eq!(output_image.color, input_image.color);
        assert_eq!(output_image.channels, input_image.channels);
        assert_eq!(output_image.texture.extent, input_image.texture.extent);
    }

    #[test]
    fn temporal_blend_requires_history_and_declares_one_frame_of_state() {
        let effect = TemporalBlendEffect::new(TemporalBlend::new(0.5).unwrap());
        assert_eq!(
            effect.temporal_requirements(),
            TemporalRequirements::new(1, 0, 0, DiscontinuityPolicy::ResetHistory)
        );

        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                16,
                16,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let error = TemporalBlendEffect::new(TemporalBlend::new(0.5).unwrap())
            .build(&mut EffectContext::new(&mut graph), input)
            .unwrap_err();
        assert_eq!(error, EffectError::MissingHistory);
    }

    #[test]
    fn temporal_blend_builds_a_pass_with_history_input() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                16,
                16,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let history = graph
            .import_history_texture(TextureDesc::rgba8_2d(16, 16, TextureUsage::SAMPLED))
            .unwrap();
        let mut chain = EffectChain::new();
        chain.push(TemporalBlendEffect::new(TemporalBlend::new(0.5).unwrap()));

        let output = chain
            .build_with_history(&mut graph, input, history)
            .unwrap();
        let plan = graph.finish().unwrap();

        assert_eq!(plan.history_textures(), &[history]);
        assert_eq!(plan.passes().len(), 1);
        assert!(matches!(
            &plan.passes()[0],
            motionforge_gpu::Pass::Compute(pass)
                if pass.reads == vec![input, history] && pass.writes == vec![output]
        ));
    }

    #[test]
    fn temporal_blend_rejects_mismatched_history_during_graph_build() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                16,
                16,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let history = graph
            .import_history_texture(TextureDesc::rgba8_2d(8, 8, TextureUsage::SAMPLED))
            .unwrap();
        let mut effect = TemporalBlendEffect::new(TemporalBlend::new(0.5).unwrap());
        let error = effect
            .build(
                &mut EffectContext::new(&mut graph).with_history_texture(history),
                input,
            )
            .unwrap_err();
        assert!(matches!(error, EffectError::HistoryMismatch { .. }));
    }

    #[test]
    fn blend_effect_composes_two_layer_inputs_without_backend_types() {
        let mut graph = RenderGraph::new();
        let background = graph
            .import_texture(TextureDesc::rgba8_2d(
                16,
                16,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let foreground = graph
            .import_texture(TextureDesc::rgba8_2d(16, 16, TextureUsage::SAMPLED))
            .unwrap();
        let mut effect = BlendEffect::new(Blend::new(BlendMode::Screen, 0.75).unwrap());
        let output = effect
            .build_layers(&mut EffectContext::new(&mut graph), background, foreground)
            .unwrap();
        let plan = graph.finish().unwrap();

        assert_eq!(plan.passes().len(), 1);
        assert!(matches!(
            &plan.passes()[0],
            motionforge_gpu::Pass::Compute(pass)
                if pass.reads == vec![background, foreground] && pass.writes == vec![output]
        ));
    }
}
