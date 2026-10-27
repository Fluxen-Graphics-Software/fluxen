//! Facade graph adapters for algorithms that already own neutral graph builders.
//!
//! These adapters deliberately contain no shader or dispatch implementation. They only carry
//! graph-local inputs and delegate attachment to the corresponding algorithm or effect builder.

use motionforge_algorithms::{
    AutoLevelsGpuConfig, DenseOpticalFlow, EqualizationConfig, Fft2d, FftError, FlareSourceSet,
    GpuStatisticsGraphBuilder, GpuStatisticsPlan, GpuWatershedConfig, LuminanceSourceExtraction,
    MotionError, PhaseCorrelation, RollingShutterCorrection, SourceConfidenceReduction,
    StabilizationTransform, StatisticsGpuError, StatisticsGraphError, TrackingError,
};
pub use motionforge_algorithms::{
    GpuEqualizationGraphOutput, GpuHistogramGraphOutput, WatershedOutput,
};
use motionforge_fx::{EffectError, TemporalBlendEffect, TemporalDenoiseEffect};
use motionforge_gpu::BufferId;
use motionforge_gpu::{GraphError, GraphNode, RenderGraph, TextureId};

use crate::compositing::TemporalNode;

/// A facade node for the existing GPU equalization lowering.
pub struct EqualizationNode {
    input: TextureId,
    plan: GpuStatisticsPlan,
}

/// A facade node for percentile-based GPU auto-levels.
pub struct AutoLevelsNode {
    input: TextureId,
    plan: GpuStatisticsPlan,
}

impl AutoLevelsNode {
    /// Creates an RGBA8 auto-levels node with explicit percentile bounds.
    pub fn new(
        input: TextureId,
        extent: motionforge_core::Extent,
        format: motionforge_core::PixelFormat,
        config: AutoLevelsGpuConfig,
    ) -> Result<Self, StatisticsGpuError> {
        Ok(Self {
            input,
            plan: GpuStatisticsGraphBuilder::new(extent, format).build_auto_levels(config)?,
        })
    }
}

impl GraphNode for AutoLevelsNode {
    type Output = GpuEqualizationGraphOutput;
    type Error = StatisticsGraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.plan.add_auto_levels_to_graph(graph, self.input)
    }
}

impl EqualizationNode {
    /// Creates an RGBA8 equalization node for a graph-local input descriptor.
    pub fn new(
        input: TextureId,
        extent: motionforge_core::Extent,
        format: motionforge_core::PixelFormat,
        config: EqualizationConfig,
    ) -> Result<Self, StatisticsGpuError> {
        Ok(Self {
            input,
            plan: GpuStatisticsGraphBuilder::new(extent, format).build_equalization(config)?,
        })
    }
}

impl GraphNode for EqualizationNode {
    type Output = GpuEqualizationGraphOutput;
    type Error = StatisticsGraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.plan.add_equalization_to_graph(graph, self.input)
    }
}

/// A facade node for the histogram and reduction portion of GPU statistics.
pub struct HistogramNode {
    input: TextureId,
    plan: GpuStatisticsPlan,
}

impl HistogramNode {
    /// Creates a brightness-histogram node for an RGBA8 graph input.
    pub fn new(
        input: TextureId,
        extent: motionforge_core::Extent,
        format: motionforge_core::PixelFormat,
    ) -> Result<Self, StatisticsGpuError> {
        Ok(Self {
            input,
            plan: GpuStatisticsGraphBuilder::new(extent, format).build_histogram()?,
        })
    }
}

impl GraphNode for HistogramNode {
    type Output = GpuHistogramGraphOutput;
    type Error = StatisticsGraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.plan.add_histogram_to_graph(graph, self.input)
    }
}

/// A direct graph node for bounded in-place GPU watershed propagation.
pub struct WatershedNode {
    labels: BufferId,
    foreground: BufferId,
    config: GpuWatershedConfig,
}

impl WatershedNode {
    /// Creates a watershed node from a validated bounded GPU configuration.
    pub const fn new(labels: BufferId, foreground: BufferId, config: GpuWatershedConfig) -> Self {
        Self {
            labels,
            foreground,
            config,
        }
    }
}

impl GraphNode for WatershedNode {
    type Output = WatershedOutput;
    type Error = GraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.config
            .add_to_graph(graph, self.labels, self.foreground)
    }
}

/// A typed facade adapter for a one-texture algorithm graph builder.
pub trait UnaryGraphOperation {
    /// Validation or graph-construction error returned by the delegated builder.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Adds the operation to an existing graph without submitting backend work.
    fn attach_unary(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, Self::Error>;
}

/// Carries one graph input and delegates to an existing unary algorithm builder.
pub struct UnaryAlgorithmNode<O> {
    input: TextureId,
    operation: O,
}

impl<O> UnaryAlgorithmNode<O> {
    /// Creates a generic facade node for a unary graph operation.
    pub const fn new(input: TextureId, operation: O) -> Self {
        Self { input, operation }
    }
}

impl<O: UnaryGraphOperation> GraphNode for UnaryAlgorithmNode<O> {
    type Output = TextureId;
    type Error = O::Error;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.operation.attach_unary(graph, self.input)
    }
}

impl UnaryGraphOperation for Fft2d {
    type Error = GraphError;

    fn attach_unary(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, Self::Error> {
        self.add_to_graph(graph, input)
    }
}

impl UnaryGraphOperation for RollingShutterCorrection {
    type Error = GraphError;

    fn attach_unary(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, Self::Error> {
        self.add_to_graph(graph, input)
    }
}

impl UnaryGraphOperation for StabilizationTransform {
    type Error = GraphError;

    fn attach_unary(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, Self::Error> {
        self.add_to_graph(graph, input)
    }
}

impl UnaryGraphOperation for LuminanceSourceExtraction {
    type Error = GraphError;

    fn attach_unary(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, Self::Error> {
        self.add_to_graph(graph, input)
    }
}

/// A named one-input FFT graph node.
pub struct FftNode {
    inner: UnaryAlgorithmNode<Fft2d>,
}

impl FftNode {
    /// Creates a forward FFT node for a power-of-two extent.
    pub fn forward(input: TextureId, width: u32, height: u32) -> Result<Self, FftError> {
        Ok(Self {
            inner: UnaryAlgorithmNode::new(input, Fft2d::forward(width, height)?),
        })
    }

    /// Creates an inverse FFT node for a power-of-two extent.
    pub fn inverse(input: TextureId, width: u32, height: u32) -> Result<Self, FftError> {
        Ok(Self {
            inner: UnaryAlgorithmNode::new(input, Fft2d::inverse(width, height)?),
        })
    }
}

impl GraphNode for FftNode {
    type Output = TextureId;
    type Error = GraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.inner.attach(graph)
    }
}

/// A direct two-frame dense optical-flow graph node.
pub struct DenseOpticalFlowNode {
    reference: TextureId,
    current: TextureId,
    operation: DenseOpticalFlow,
}

impl DenseOpticalFlowNode {
    /// Creates a dense-flow node after validating the image extent and window radius.
    pub fn new(
        reference: TextureId,
        current: TextureId,
        width: u32,
        height: u32,
        window_radius: u32,
    ) -> Result<Self, MotionError> {
        Ok(Self {
            reference,
            current,
            operation: DenseOpticalFlow::new(width, height, window_radius)?,
        })
    }

    /// Creates a dense-flow node using the dimensions encoded by the operation.
    pub fn from_operation(
        reference: TextureId,
        current: TextureId,
        operation: DenseOpticalFlow,
    ) -> Self {
        Self {
            reference,
            current,
            operation,
        }
    }
}

impl GraphNode for DenseOpticalFlowNode {
    type Output = TextureId;
    type Error = GraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.operation
            .add_to_graph(graph, self.reference, self.current)
    }
}

/// A direct two-frame phase-correlation graph node.
pub struct PhaseCorrelationNode {
    reference: TextureId,
    current: TextureId,
    operation: PhaseCorrelation,
}

impl PhaseCorrelationNode {
    /// Creates a phase-correlation node for a power-of-two frame extent.
    pub fn new(
        reference: TextureId,
        current: TextureId,
        width: u32,
        height: u32,
    ) -> Result<Self, FftError> {
        Ok(Self {
            reference,
            current,
            operation: PhaseCorrelation::new(width, height)?,
        })
    }

    /// Creates a phase-correlation node from an already validated operation.
    pub const fn from_operation(
        reference: TextureId,
        current: TextureId,
        operation: PhaseCorrelation,
    ) -> Self {
        Self {
            reference,
            current,
            operation,
        }
    }
}

impl GraphNode for PhaseCorrelationNode {
    type Output = TextureId;
    type Error = GraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.operation
            .add_to_graph(graph, self.reference, self.current)
    }
}

/// A named graph node for rolling-shutter correction.
pub struct RollingShutterNode {
    inner: UnaryAlgorithmNode<RollingShutterCorrection>,
}

impl RollingShutterNode {
    /// Creates a rolling-shutter node from a validated row model.
    pub const fn new(input: TextureId, operation: RollingShutterCorrection) -> Self {
        Self {
            inner: UnaryAlgorithmNode::new(input, operation),
        }
    }
}

impl GraphNode for RollingShutterNode {
    type Output = TextureId;
    type Error = GraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.inner.attach(graph)
    }
}

/// A named graph node for camera-trajectory stabilization.
pub struct StabilizationNode {
    inner: UnaryAlgorithmNode<StabilizationTransform>,
}

impl StabilizationNode {
    /// Creates a stabilization node from a validated transform and crop policy.
    pub const fn new(input: TextureId, operation: StabilizationTransform) -> Self {
        Self {
            inner: UnaryAlgorithmNode::new(input, operation),
        }
    }
}

impl GraphNode for StabilizationNode {
    type Output = TextureId;
    type Error = GraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.inner.attach(graph)
    }
}

/// A named graph node for luminance extraction used by lens-flare tracking.
pub struct FlareSourceExtractionNode {
    inner: UnaryAlgorithmNode<LuminanceSourceExtraction>,
}

impl FlareSourceExtractionNode {
    /// Creates a source-extraction node with validated threshold and softness.
    pub fn new(input: TextureId, threshold: f32, softness: f32) -> Result<Self, TrackingError> {
        Ok(Self {
            inner: UnaryAlgorithmNode::new(
                input,
                LuminanceSourceExtraction::new(threshold, softness)?,
            ),
        })
    }
}

impl GraphNode for FlareSourceExtractionNode {
    type Output = TextureId;
    type Error = GraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.inner.attach(graph)
    }
}

/// A graph node that reduces a confidence map into per-source flare visibility.
pub struct FlareVisibilityNode {
    confidence_map: TextureId,
    sources: FlareSourceSet,
    reduction: SourceConfidenceReduction,
}

impl FlareVisibilityNode {
    /// Creates a visibility node with explicit source positions and reduction policy.
    pub fn new(
        confidence_map: TextureId,
        sources: FlareSourceSet,
        threshold: f32,
        softness: f32,
    ) -> Result<Self, TrackingError> {
        Ok(Self {
            confidence_map,
            sources,
            reduction: SourceConfidenceReduction::new(threshold, softness)?,
        })
    }
}

impl GraphNode for FlareVisibilityNode {
    type Output = TextureId;
    type Error = GraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.reduction
            .add_to_graph(graph, self.confidence_map, &self.sources)
    }
}

/// A named temporal denoise graph node with an explicit history binding.
pub struct TemporalDenoiseNode {
    inner: TemporalNode<TemporalDenoiseEffect>,
}

impl TemporalDenoiseNode {
    /// Creates a temporal denoise node that must be bound to history before attachment.
    pub const fn new(input: TextureId, config: motionforge_algorithms::TemporalDenoise) -> Self {
        Self {
            inner: TemporalNode::new(input, TemporalDenoiseEffect::new(config)),
        }
    }

    /// Binds the graph-local persistent history texture.
    pub const fn with_history(mut self, history: TextureId) -> Self {
        self.inner = self.inner.with_history_texture(history);
        self
    }
}

impl GraphNode for TemporalDenoiseNode {
    type Output = TextureId;
    type Error = EffectError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.inner.attach(graph)
    }
}

/// A named temporal blend graph node with an explicit history binding.
pub struct TemporalBlendNode {
    inner: TemporalNode<TemporalBlendEffect>,
}

impl TemporalBlendNode {
    /// Creates a temporal blend node that must be bound to history before attachment.
    pub const fn new(input: TextureId, config: motionforge_algorithms::TemporalBlend) -> Self {
        Self {
            inner: TemporalNode::new(input, TemporalBlendEffect::new(config)),
        }
    }

    /// Binds the graph-local persistent history texture.
    pub const fn with_history(mut self, history: TextureId) -> Self {
        self.inner = self.inner.with_history_texture(history);
        self
    }
}

impl GraphNode for TemporalBlendNode {
    type Output = TextureId;
    type Error = EffectError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.inner.attach(graph)
    }
}
