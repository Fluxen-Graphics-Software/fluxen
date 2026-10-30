use std::{collections::VecDeque, error::Error, fmt};

use motionforge_core::{
    BufferDesc, BufferRange, BufferRangeError, BufferUsage, Frame, FrameDesc, FrameError,
    ImageBuffer, ResourceDimension, TemporalFrameAction, TemporalRequirements, TextureDesc,
};
use motionforge_gpu::{
    BufferId, ExecutionReport, Executor, GraphError, GraphOutputs, OutputBinding,
    OutputBindingError, OutputResource, Pass, RenderGraph, ReportValue, SegmentedExecutionError,
    SegmentedExecutionReport, SegmentedExecutor, SubmissionStatus,
};
use motionforge_wgpu::{
    BufferReadback, GpuTemporalSession, OutputReadback, OutputReadbackRequest,
    OutputReadbackTicket, ReadbackTicket, TemporalExecution, WgpuBackend, WgpuBackendError,
    WgpuHostTensorBridge, WgpuSubmission,
};

/// A completed frame returned by [`GraphSession`].
#[derive(Debug, PartialEq)]
pub struct ProcessedFrame {
    /// Semantic frame metadata supplied at submission time.
    pub descriptor: FrameDesc,
    /// Tightly packed bytes in the final graph texture format.
    pub pixels: Vec<u8>,
    /// Temporal scheduling metadata for this completed frame, when enabled.
    pub temporal: Option<TemporalFrameReport>,
}

/// Temporal action and generation observed for a completed graph frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TemporalFrameReport {
    /// Action selected before execution.
    pub action: TemporalFrameAction,
    /// History generation after the action was selected.
    pub generation: u64,
}

/// Reasons why a graph cannot use the bounded temporal session mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemporalConfigurationError {
    /// The first implementation supports exactly one in-flight frame.
    CapacityMustBeOne,
    /// Exactly one history texture is required.
    HistoryCountMustBeOne,
    /// History, input, and output descriptors must match exactly.
    HistoryDescriptorMismatch,
    /// Lookahead, latency, or a history window other than one is unsupported.
    RequirementsExceedBoundedMode,
}

struct PendingFrame {
    descriptor: FrameDesc,
    submission: WgpuSubmission,
    readback: ReadbackTicket,
    pixels: Option<Vec<u8>>,
    submission_ready: bool,
    history_slot: Option<usize>,
    temporal: Option<TemporalFrameReport>,
}

struct PendingOutputBatch {
    descriptor: FrameDesc,
    submission: WgpuSubmission,
    readbacks: Vec<PendingOutputReadback>,
    values: Vec<Option<GraphOutputValue>>,
    report: ExecutionReport,
    submission_ready: bool,
    runtime_region_index: Option<usize>,
    runtime_repeats_remaining: u64,
    runtime_slot_leased: bool,
}

enum PendingOutputReadback {
    Texture {
        binding: OutputBinding,
        descriptor: TextureDesc,
        ticket: OutputReadbackTicket,
    },
    Buffer {
        binding: OutputBinding,
        ticket: OutputReadbackTicket,
    },
    RuntimeStatus {
        ticket: OutputReadbackTicket,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BufferOutputSelection {
    buffer: BufferId,
    descriptor: BufferDesc,
    range: BufferRange,
}

struct CompiledPlan {
    plan: motionforge_gpu::RenderPlan,
    input: motionforge_gpu::TextureId,
    output: motionforge_gpu::TextureId,
    output_desc: TextureDesc,
}

/// The graph output selected for a [`GraphSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphSessionOutput {
    /// Logical texture read back by the session.
    pub texture: motionforge_gpu::TextureId,
    /// Descriptor of the selected logical texture after graph compilation.
    pub descriptor: TextureDesc,
}

/// A typed value returned by a unified graph output batch.
#[derive(Debug, PartialEq)]
pub enum GraphOutputValue {
    /// Tightly packed bytes and descriptor of a graph texture.
    Texture {
        /// Descriptor of the logical texture that was read back.
        descriptor: TextureDesc,
        /// Tightly packed texture bytes.
        pixels: Vec<u8>,
    },
    /// Asynchronously read storage-buffer bytes.
    Buffer(BufferReadback),
}

/// One named, typed output in a completed graph output batch.
#[derive(Debug, PartialEq)]
pub struct GraphOutput {
    /// Stable application-facing output name.
    pub name: String,
    /// Logical graph resource selected for this output.
    pub resource: OutputResource,
    /// Typed readback value.
    pub value: GraphOutputValue,
}

/// Completed outputs from one graph submission.
#[derive(Debug, PartialEq)]
pub struct GraphOutputBatch {
    /// Frame metadata retained for every output in the batch.
    pub descriptor: FrameDesc,
    /// Outputs in the exact order declared in [`GraphOutputs`].
    pub outputs: Vec<GraphOutput>,
    /// Runtime metrics for this one submission and its readbacks.
    pub report: ExecutionReport,
}

/// A graph requirement that the texture-only [`GraphSession`] cannot execute yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionCapability {
    /// The graph contains storage-buffer resources or passes.
    Buffers,
    /// The graph contains tensor resources.
    Tensors,
    /// The graph declares an image/tensor conversion boundary.
    TensorConversions,
    /// The graph contains an external execution boundary such as ONNX.
    ExternalExecution,
    /// The graph requires persistent temporal history.
    TemporalHistory,
    /// A graph pass produces more than one output resource.
    MultiOutput,
    /// The graph contains more than one runtime repeat region.
    MultipleRuntimeRepeatRegions,
    /// The selected buffer output cannot be read back by this wgpu session contract.
    BufferReadback,
    /// The graph input is not a two-dimensional texture.
    InputDimension,
    /// The graph output is not a two-dimensional texture.
    OutputDimension,
    /// The graph input format is not supported by this session API. The current wgpu session
    /// accepts packed RGBA8, RGBA16F, and RGBA32F textures.
    InputFormat,
    /// The graph output format is not supported by this session API. The current wgpu session
    /// accepts packed RGBA8, RGBA16F, and RGBA32F textures.
    OutputFormat,
}

/// Errors returned by the bounded wgpu processing session.
#[derive(Debug)]
pub enum ProcessingSessionError {
    /// The selected backend could not execute or read back the frame.
    Backend(WgpuBackendError),
    /// The graph contract was invalid.
    Graph(GraphError),
    /// A tensor conversion could not be resolved into an executable boundary.
    TensorConversion(motionforge_gpu::TensorConversionExecutionError),
    /// An effect could not build its graph pass.
    Effect(motionforge_fx::EffectError),
    /// The input byte length did not match the frame descriptor.
    InputLength { expected: usize, actual: usize },
    /// The bounded queue is full and must be polled before another submission.
    QueueFull { capacity: usize },
    /// The session currently accepts only two-dimensional image frames.
    UnsupportedDimension,
    /// A submitted frame does not match the graph input descriptor.
    InputDescriptorMismatch {
        /// Descriptor declared by the graph.
        expected: TextureDesc,
        /// Descriptor supplied for the frame.
        actual: TextureDesc,
    },
    /// The graph requires a resource or execution capability not implemented by this session.
    UnsupportedCapability {
        /// Capability that must be handled by another execution surface.
        capability: SessionCapability,
    },
    /// The graph or scheduler is outside the bounded temporal contract.
    TemporalConfiguration { reason: TemporalConfigurationError },
    /// Temporal GPU orchestration failed.
    Temporal(motionforge_wgpu::TemporalSessionError),
    /// Processed frame metadata or output bytes were invalid.
    Frame(FrameError),
    /// The backend returned bytes that do not match the selected output descriptor.
    OutputLength { expected: usize, actual: usize },
    /// A selected buffer range is invalid for its logical descriptor.
    BufferRange(BufferRangeError),
    /// A buffer readback range is not aligned to the backend's four-byte copy granularity.
    BufferReadbackAlignment { offset: u64, size: u64 },
    /// A named graph output binding is invalid for this session.
    OutputBinding(OutputBindingError),
}

/// Errors returned by the bounded host-staged graph runtime.
#[derive(Debug)]
pub enum HostStagedProcessingError<E>
where
    E: Error + Send + Sync + 'static,
{
    /// The session or its graph violates the bounded host-staged contract.
    Session(ProcessingSessionError),
    /// The backend, tensor bridge, or external executor failed during segmentation.
    Segmented(Box<SegmentedExecutionError<WgpuBackendError, E, WgpuBackendError>>),
}

impl<E> fmt::Display for HostStagedProcessingError<E>
where
    E: Error + Send + Sync + 'static,
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Session(error) => error.fmt(formatter),
            Self::Segmented(error) => error.fmt(formatter),
        }
    }
}

impl<E> Error for HostStagedProcessingError<E>
where
    E: Error + Send + Sync + 'static,
{
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Session(error) => Some(error),
            Self::Segmented(error) => Some(error),
        }
    }
}

impl<E> From<ProcessingSessionError> for HostStagedProcessingError<E>
where
    E: Error + Send + Sync + 'static,
{
    fn from(error: ProcessingSessionError) -> Self {
        Self::Session(error)
    }
}

impl fmt::Display for ProcessingSessionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Backend(error) => write!(formatter, "processing backend failed: {error}"),
            Self::Graph(error) => write!(formatter, "processing graph failed: {error}"),
            Self::TensorConversion(error) => {
                write!(formatter, "tensor conversion failed: {error}")
            }
            Self::Effect(error) => write!(formatter, "processing effect failed: {error}"),
            Self::InputLength { expected, actual } => {
                write!(formatter, "input has {actual} bytes, expected {expected}")
            }
            Self::QueueFull { capacity } => {
                write!(formatter, "processing queue is full ({capacity} frames)")
            }
            Self::UnsupportedDimension => {
                formatter.write_str("processing session currently requires a 2D image frame")
            }
            Self::InputDescriptorMismatch { expected, actual } => write!(
                formatter,
                "graph input descriptor {expected:?} does not match frame descriptor {actual:?}"
            ),
            Self::UnsupportedCapability { capability } => {
                write!(formatter, "graph session does not support {capability:?}")
            }
            Self::TemporalConfiguration { reason } => {
                write!(
                    formatter,
                    "temporal graph session configuration is invalid: {reason:?}"
                )
            }
            Self::Temporal(error) => write!(formatter, "temporal session failed: {error}"),
            Self::Frame(error) => write!(formatter, "processed frame is invalid: {error}"),
            Self::OutputLength { expected, actual } => {
                write!(formatter, "output has {actual} bytes, expected {expected}")
            }
            Self::BufferRange(error) => {
                write!(formatter, "buffer output range is invalid: {error}")
            }
            Self::BufferReadbackAlignment { offset, size } => write!(
                formatter,
                "buffer output range {offset}..{} is not four-byte aligned",
                offset.saturating_add(*size)
            ),
            Self::OutputBinding(error) => {
                write!(formatter, "graph output binding is invalid: {error}")
            }
        }
    }
}

impl Error for ProcessingSessionError {}

impl From<WgpuBackendError> for ProcessingSessionError {
    fn from(error: WgpuBackendError) -> Self {
        Self::Backend(error)
    }
}

impl From<GraphError> for ProcessingSessionError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
}

impl From<motionforge_gpu::TensorConversionExecutionError> for ProcessingSessionError {
    fn from(error: motionforge_gpu::TensorConversionExecutionError) -> Self {
        Self::TensorConversion(error)
    }
}

impl From<FrameError> for ProcessingSessionError {
    fn from(error: FrameError) -> Self {
        Self::Frame(error)
    }
}

impl From<BufferRangeError> for ProcessingSessionError {
    fn from(error: BufferRangeError) -> Self {
        Self::BufferRange(error)
    }
}

impl From<OutputBindingError> for ProcessingSessionError {
    fn from(error: OutputBindingError) -> Self {
        Self::OutputBinding(error)
    }
}

impl From<motionforge_fx::EffectError> for ProcessingSessionError {
    fn from(error: motionforge_fx::EffectError) -> Self {
        Self::Effect(error)
    }
}

impl From<motionforge_wgpu::TemporalSessionError> for ProcessingSessionError {
    fn from(error: motionforge_wgpu::TemporalSessionError) -> Self {
        Self::Temporal(error)
    }
}

/// A graph-owned wgpu runtime session.
///
/// The graph remains declarative after construction. The session owns uploads, bounded
/// in-flight submissions, asynchronous readback, and completion ordering. The graph input must
/// have an upload pass so its payload can be replaced for each submitted frame.
pub struct GraphSession {
    executor: Executor<WgpuBackend>,
    compiled_plan: CompiledPlan,
    pending: VecDeque<PendingFrame>,
    pending_output_batches: VecDeque<PendingOutputBatch>,
    input_pool: Vec<Vec<u8>>,
    capacity: usize,
    temporal: Option<TemporalRuntime>,
    buffer_output: Option<BufferOutputSelection>,
    output_bindings: GraphOutputs,
    output_ranges: Vec<Option<BufferRange>>,
    host_staged: bool,
}

struct TemporalRuntime {
    session: GpuTemporalSession,
    history_texture: motionforge_gpu::TextureId,
}

impl GraphSession {
    fn compile_plan(
        graph: RenderGraph,
        input: motionforge_gpu::TextureId,
        output: motionforge_gpu::TextureId,
        allow_temporal: bool,
    ) -> Result<(CompiledPlan, GraphSessionOutput), ProcessingSessionError> {
        let plan = graph.finish()?;
        Self::preflight_plan(&plan, input, output, allow_temporal)?;
        let (mut plan, _) = plan.optimize_for(output)?;
        Self::preflight_plan(&plan, input, output, allow_temporal)?;
        let output_desc = plan
            .textures()
            .iter()
            .find(|resource| resource.id == output)
            .map(|resource| resource.desc)
            .ok_or(GraphError::UnknownTexture { texture: output })?;
        if !plan.passes().iter().any(|pass| {
            matches!(
                pass,
                motionforge_gpu::Pass::Upload { texture, .. } if *texture == input
            )
        }) {
            return Err(GraphError::MissingUpload { texture: input }.into());
        }
        plan.fuse_pointwise();
        let selected = GraphSessionOutput {
            texture: output,
            descriptor: output_desc,
        };
        Ok((
            CompiledPlan {
                plan,
                input,
                output,
                output_desc,
            },
            selected,
        ))
    }

    fn compile_outputs_plan(
        graph: RenderGraph,
        input: motionforge_gpu::TextureId,
        outputs: &GraphOutputs,
    ) -> Result<(CompiledPlan, Vec<Option<BufferRange>>), ProcessingSessionError> {
        if outputs.bindings().is_empty() {
            return Err(GraphError::EmptyOutputSelection.into());
        }
        let plan = graph.finish()?;
        plan.validate_output_bindings(outputs.bindings())?;
        let resources = outputs
            .bindings()
            .iter()
            .map(|binding| binding.resource.clone())
            .collect::<Vec<_>>();
        let (mut plan, _) = plan.optimize_for_outputs(&resources)?;
        Self::preflight_outputs_plan(&plan, input, outputs)?;
        if !plan.passes().iter().any(|pass| {
            matches!(
                pass,
                motionforge_gpu::Pass::Upload { texture, .. } if *texture == input
            )
        }) {
            return Err(GraphError::MissingUpload { texture: input }.into());
        }
        plan.fuse_pointwise();

        let input_desc = plan
            .textures()
            .iter()
            .find(|resource| resource.id == input)
            .expect("validated input texture")
            .desc;
        let selected_texture = outputs.bindings().iter().find_map(|binding| {
            let OutputResource::Texture(texture) = binding.resource else {
                return None;
            };
            plan.textures()
                .iter()
                .find(|resource| resource.id == texture)
                .map(|resource| (texture, resource.desc))
        });
        let (output, output_desc) = selected_texture.unwrap_or((input, input_desc));
        let ranges = outputs
            .bindings()
            .iter()
            .map(|binding| match binding.resource {
                OutputResource::Buffer(buffer) => {
                    let descriptor = plan
                        .buffers()
                        .iter()
                        .find(|resource| resource.id == buffer)
                        .expect("validated output buffer")
                        .desc;
                    Some(
                        binding
                            .buffer_range
                            .unwrap_or(BufferRange::new(0, descriptor.size)),
                    )
                }
                _ => None,
            })
            .collect();
        Ok((
            CompiledPlan {
                plan,
                input,
                output,
                output_desc,
            },
            ranges,
        ))
    }

    fn preflight_outputs_plan(
        plan: &motionforge_gpu::RenderPlan,
        input: motionforge_gpu::TextureId,
        outputs: &GraphOutputs,
    ) -> Result<(), ProcessingSessionError> {
        if !plan.textures().iter().any(|resource| resource.id == input) {
            return Err(GraphError::UnknownTexture { texture: input }.into());
        }
        let input_desc = plan
            .textures()
            .iter()
            .find(|resource| resource.id == input)
            .expect("input existence was checked")
            .desc;
        if input_desc.dimension != ResourceDimension::D2 {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::InputDimension,
            });
        }
        if !supports_graph_session_format(input_desc.format) {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::InputFormat,
            });
        }
        if !plan.history_textures().is_empty() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::TemporalHistory,
            });
        }
        if !plan.tensor_conversions().is_empty() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::TensorConversions,
            });
        }
        if !plan.tensors().is_empty() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::Tensors,
            });
        }
        if plan
            .passes()
            .iter()
            .any(|pass| matches!(pass, Pass::ExternalInference(_)))
        {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::ExternalExecution,
            });
        }
        for binding in outputs.bindings() {
            match binding.resource {
                OutputResource::Texture(texture) => {
                    let descriptor = plan
                        .textures()
                        .iter()
                        .find(|resource| resource.id == texture)
                        .expect("validated output texture")
                        .desc;
                    if descriptor.dimension != ResourceDimension::D2 {
                        return Err(ProcessingSessionError::UnsupportedCapability {
                            capability: SessionCapability::OutputDimension,
                        });
                    }
                    if !supports_graph_session_format(descriptor.format) {
                        return Err(ProcessingSessionError::UnsupportedCapability {
                            capability: SessionCapability::OutputFormat,
                        });
                    }
                }
                OutputResource::Buffer(buffer) => {
                    let descriptor = plan
                        .buffers()
                        .iter()
                        .find(|resource| resource.id == buffer)
                        .expect("validated output buffer")
                        .desc;
                    if !descriptor.usage.contains(BufferUsage::COPY_SRC)
                        || descriptor.size == 0
                        || !descriptor.size.is_multiple_of(4)
                    {
                        return Err(ProcessingSessionError::UnsupportedCapability {
                            capability: SessionCapability::BufferReadback,
                        });
                    }
                    if let Some(range) = binding.buffer_range {
                        range.validate(descriptor)?;
                        if range.size == 0
                            || !range.offset.is_multiple_of(4)
                            || !range.size.is_multiple_of(4)
                        {
                            return Err(ProcessingSessionError::BufferReadbackAlignment {
                                offset: range.offset,
                                size: range.size,
                            });
                        }
                    }
                }
                OutputResource::Tensor(_) => {
                    return Err(ProcessingSessionError::UnsupportedCapability {
                        capability: SessionCapability::Tensors,
                    });
                }
                OutputResource::External(_) => {
                    return Err(ProcessingSessionError::UnsupportedCapability {
                        capability: SessionCapability::ExternalExecution,
                    });
                }
            }
        }
        Ok(())
    }

    fn preflight_plan(
        plan: &motionforge_gpu::RenderPlan,
        input: motionforge_gpu::TextureId,
        output: motionforge_gpu::TextureId,
        allow_temporal: bool,
    ) -> Result<(), ProcessingSessionError> {
        if !plan.textures().iter().any(|resource| resource.id == input) {
            return Err(GraphError::UnknownTexture { texture: input }.into());
        }
        let input_desc = plan
            .textures()
            .iter()
            .find(|resource| resource.id == input)
            .expect("input existence was checked")
            .desc;
        let output_desc = plan
            .textures()
            .iter()
            .find(|resource| resource.id == output)
            .ok_or(GraphError::UnknownTexture { texture: output })?
            .desc;
        if input_desc.dimension != ResourceDimension::D2 {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::InputDimension,
            });
        }
        if output_desc.dimension != ResourceDimension::D2 {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::OutputDimension,
            });
        }
        if !supports_graph_session_format(input_desc.format) {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::InputFormat,
            });
        }
        if !supports_graph_session_format(output_desc.format) {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::OutputFormat,
            });
        }
        if !plan.buffers().is_empty() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::Buffers,
            });
        }
        if plan
            .passes()
            .iter()
            .any(|pass| matches!(pass, motionforge_gpu::Pass::ExternalInference(_)))
        {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::ExternalExecution,
            });
        }
        if !plan.tensor_conversions().is_empty() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::TensorConversions,
            });
        }
        if !allow_temporal && !plan.history_textures().is_empty() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::TemporalHistory,
            });
        }
        if allow_temporal {
            Self::validate_temporal_plan(plan, input, output)?;
        }
        if !plan.tensors().is_empty() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::Tensors,
            });
        }
        if plan.passes().iter().any(|pass| {
            matches!(
                pass,
                motionforge_gpu::Pass::BufferUpload { .. }
                    | motionforge_gpu::Pass::BufferCompute(_)
            ) || matches!(
                pass,
                motionforge_gpu::Pass::MixedCompute(compute)
                    if !compute.buffer_bindings.is_empty()
                        || !compute.buffer_reads.is_empty()
                        || !compute.buffer_writes.is_empty()
            )
        }) {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::Buffers,
            });
        }
        if plan.passes().iter().any(|pass| match pass {
            motionforge_gpu::Pass::Compute(compute) => compute.writes.len() > 1,
            motionforge_gpu::Pass::MixedCompute(compute) => compute.writes.len() > 1,
            motionforge_gpu::Pass::Upload { .. }
            | motionforge_gpu::Pass::BufferUpload { .. }
            | motionforge_gpu::Pass::BufferCompute(_)
            | motionforge_gpu::Pass::ExternalInference(_) => false,
        }) {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::MultiOutput,
            });
        }
        Ok(())
    }

    fn preflight_buffer_plan(
        plan: &motionforge_gpu::RenderPlan,
        input: motionforge_gpu::TextureId,
        output: BufferId,
        range: BufferRange,
    ) -> Result<(), ProcessingSessionError> {
        if !plan.textures().iter().any(|resource| resource.id == input) {
            return Err(GraphError::UnknownTexture { texture: input }.into());
        }
        let input_desc = plan
            .textures()
            .iter()
            .find(|resource| resource.id == input)
            .expect("input existence was checked")
            .desc;
        if input_desc.dimension != ResourceDimension::D2 {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::InputDimension,
            });
        }
        if !supports_graph_session_format(input_desc.format) {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::InputFormat,
            });
        }
        let output_resource = plan
            .buffers()
            .iter()
            .find(|resource| resource.id == output)
            .ok_or(GraphError::UnknownBuffer { buffer: output })?;
        if !output_resource.desc.usage.contains(BufferUsage::COPY_SRC)
            || range.size == 0
            || !range.offset.is_multiple_of(4)
            || !range.size.is_multiple_of(4)
        {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::BufferReadback,
            });
        }
        range.validate(output_resource.desc)?;
        if !plan.history_textures().is_empty() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::TemporalHistory,
            });
        }
        if !plan.tensors().is_empty() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::Tensors,
            });
        }
        if !plan.tensor_conversions().is_empty() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::TensorConversions,
            });
        }
        if plan
            .passes()
            .iter()
            .any(|pass| matches!(pass, Pass::ExternalInference(_)))
        {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::ExternalExecution,
            });
        }
        if !plan.passes().iter().any(|pass| {
            matches!(
                pass,
                Pass::Upload { texture, .. } if *texture == input
            )
        }) {
            return Err(GraphError::MissingUpload { texture: input }.into());
        }
        Ok(())
    }

    fn compile_buffer_plan(
        graph: RenderGraph,
        input: motionforge_gpu::TextureId,
        output: BufferId,
        range: BufferRange,
    ) -> Result<(CompiledPlan, BufferOutputSelection), ProcessingSessionError> {
        let plan = graph.finish()?;
        let (mut plan, _) = plan.optimize_for_outputs(&[OutputResource::Buffer(output)])?;
        Self::preflight_buffer_plan(&plan, input, output, range)?;
        plan.fuse_pointwise();
        let input_desc = plan
            .textures()
            .iter()
            .find(|resource| resource.id == input)
            .expect("buffer session input was validated")
            .desc;
        let descriptor = plan
            .buffers()
            .iter()
            .find(|resource| resource.id == output)
            .expect("buffer session output was validated")
            .desc;
        let selection = BufferOutputSelection {
            buffer: output,
            descriptor,
            range,
        };
        Ok((
            CompiledPlan {
                plan,
                input,
                output: input,
                output_desc: input_desc,
            },
            selection,
        ))
    }

    fn compile_host_staged_plan(
        graph: RenderGraph,
        input: motionforge_gpu::TextureId,
        output: motionforge_gpu::TextureId,
    ) -> Result<(CompiledPlan, GraphSessionOutput), ProcessingSessionError> {
        let mut plan = graph.finish()?;
        Self::preflight_host_staged_plan(&plan, input, output)?;
        if !plan.passes().iter().any(|pass| {
            matches!(
                pass,
                motionforge_gpu::Pass::Upload { texture, .. } if *texture == input
            )
        }) {
            return Err(GraphError::MissingUpload { texture: input }.into());
        }
        plan.fuse_pointwise();
        let output_desc = plan
            .textures()
            .iter()
            .find(|resource| resource.id == output)
            .expect("validated host-staged output")
            .desc;
        Ok((
            CompiledPlan {
                plan,
                input,
                output,
                output_desc,
            },
            GraphSessionOutput {
                texture: output,
                descriptor: output_desc,
            },
        ))
    }

    fn preflight_host_staged_plan(
        plan: &motionforge_gpu::RenderPlan,
        input: motionforge_gpu::TextureId,
        output: motionforge_gpu::TextureId,
    ) -> Result<(), ProcessingSessionError> {
        let input_desc = plan
            .textures()
            .iter()
            .find(|resource| resource.id == input)
            .ok_or(GraphError::UnknownTexture { texture: input })?
            .desc;
        let output_desc = plan
            .textures()
            .iter()
            .find(|resource| resource.id == output)
            .ok_or(GraphError::UnknownTexture { texture: output })?
            .desc;
        if input_desc.dimension != ResourceDimension::D2 {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::InputDimension,
            });
        }
        if output_desc.dimension != ResourceDimension::D2 {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::OutputDimension,
            });
        }
        if input_desc.format != motionforge_core::PixelFormat::Rgba32Float {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::InputFormat,
            });
        }
        if output_desc.format != motionforge_core::PixelFormat::Rgba32Float {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::OutputFormat,
            });
        }
        if !plan.buffers().is_empty() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::Buffers,
            });
        }
        if !plan.history_textures().is_empty() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::TemporalHistory,
            });
        }
        if plan.tensors().is_empty() || plan.tensor_conversions().is_empty() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::TensorConversions,
            });
        }
        if !plan
            .passes()
            .iter()
            .any(|pass| matches!(pass, Pass::ExternalInference(_)))
        {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::ExternalExecution,
            });
        }
        if plan.passes().iter().any(|pass| match pass {
            Pass::Compute(compute) => compute.writes.len() > 1,
            Pass::MixedCompute(compute) => compute.writes.len() > 1,
            Pass::Upload { .. }
            | Pass::BufferUpload { .. }
            | Pass::BufferCompute(_)
            | Pass::ExternalInference(_) => false,
        }) {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::MultiOutput,
            });
        }
        for conversion in plan.tensor_conversions() {
            let execution = plan.tensor_conversion_execution(conversion)?;
            if execution.texture_desc.format != motionforge_core::PixelFormat::Rgba32Float
                || execution.tensor_desc.layout != motionforge_core::TensorLayout::NHWC
                || execution.tensor_desc.memory != motionforge_gpu::TensorMemory::Host
            {
                return Err(ProcessingSessionError::UnsupportedCapability {
                    capability: SessionCapability::TensorConversions,
                });
            }
        }
        if !plan.tensor_conversions().iter().any(|conversion| {
            conversion.kind == motionforge_gpu::TensorConversionKind::ImageToTensor
                && conversion.texture == output
        }) {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::TensorConversions,
            });
        }
        Ok(())
    }

    fn validate_temporal_options(
        capacity: usize,
        requirements: TemporalRequirements,
    ) -> Result<(), ProcessingSessionError> {
        if capacity != 1 {
            return Err(ProcessingSessionError::TemporalConfiguration {
                reason: TemporalConfigurationError::CapacityMustBeOne,
            });
        }
        if requirements.history != 1 || requirements.lookahead != 0 || requirements.latency != 0 {
            return Err(ProcessingSessionError::TemporalConfiguration {
                reason: TemporalConfigurationError::RequirementsExceedBoundedMode,
            });
        }
        Ok(())
    }

    fn validate_temporal_plan(
        plan: &motionforge_gpu::RenderPlan,
        input: motionforge_gpu::TextureId,
        output: motionforge_gpu::TextureId,
    ) -> Result<(), ProcessingSessionError> {
        if plan.history_textures().len() != 1 {
            return Err(ProcessingSessionError::TemporalConfiguration {
                reason: TemporalConfigurationError::HistoryCountMustBeOne,
            });
        }
        let history = plan
            .textures()
            .iter()
            .find(|resource| resource.id == plan.history_textures()[0])
            .expect("history resource exists")
            .desc;
        let input_desc = plan
            .textures()
            .iter()
            .find(|resource| resource.id == input)
            .expect("input resource exists")
            .desc;
        let output_desc = plan
            .textures()
            .iter()
            .find(|resource| resource.id == output)
            .expect("output resource exists")
            .desc;
        if history != input_desc || history != output_desc {
            return Err(ProcessingSessionError::TemporalConfiguration {
                reason: TemporalConfigurationError::HistoryDescriptorMismatch,
            });
        }
        Ok(())
    }

    /// Validates a graph without creating a backend or allocating GPU resources.
    pub fn preflight(
        graph: RenderGraph,
        input: motionforge_gpu::TextureId,
        output: motionforge_gpu::TextureId,
    ) -> Result<GraphSessionOutput, ProcessingSessionError> {
        let (_, selected) = Self::compile_plan(graph, input, output, false)?;
        Ok(selected)
    }

    /// Validates the bounded RGBA32F host-staged external graph contract without creating a GPU
    /// backend. The graph must contain image/tensor conversions and one external pass; provider
    /// execution remains supplied by [`Self::process_host_staged`].
    pub fn preflight_host_staged(
        graph: RenderGraph,
        input: motionforge_gpu::TextureId,
        output: motionforge_gpu::TextureId,
    ) -> Result<GraphSessionOutput, ProcessingSessionError> {
        let (_, selected) = Self::compile_host_staged_plan(graph, input, output)?;
        Ok(selected)
    }

    /// Validates the one-history, one-in-flight temporal graph contract.
    pub fn preflight_temporal(
        graph: RenderGraph,
        input: motionforge_gpu::TextureId,
        output: motionforge_gpu::TextureId,
        capacity: usize,
        requirements: TemporalRequirements,
    ) -> Result<GraphSessionOutput, ProcessingSessionError> {
        Self::validate_temporal_options(capacity, requirements)?;
        let (_, selected) = Self::compile_plan(graph, input, output, true)?;
        Ok(selected)
    }

    /// Validates a graph that reads a texture input and returns a storage-buffer result.
    ///
    /// The selected range must be non-empty and four-byte aligned because the current wgpu
    /// readback implementation uses `copy_buffer_to_buffer` into an asynchronously mapped
    /// staging buffer. The graph must remain GPU-only apart from that final readback.
    pub fn preflight_buffer_output(
        graph: RenderGraph,
        input: motionforge_gpu::TextureId,
        output: BufferId,
        range: BufferRange,
    ) -> Result<BufferRange, ProcessingSessionError> {
        let (_, selection) = Self::compile_buffer_plan(graph, input, output, range)?;
        Ok(selection.range)
    }

    /// Creates a bounded session for an ordered set of texture and storage-buffer outputs.
    ///
    /// Each call to [`Self::submit_outputs`] starts one graph execution. Plans with a runtime repeat
    /// region may submit additional GPU chunks while polling. Readbacks are returned in output order.
    pub fn new_outputs(
        graph: RenderGraph,
        input: motionforge_gpu::TextureId,
        outputs: GraphOutputs,
        capacity: usize,
    ) -> Result<Self, ProcessingSessionError> {
        if capacity == 0 {
            return Err(ProcessingSessionError::QueueFull { capacity });
        }
        let (compiled_plan, output_ranges) = Self::compile_outputs_plan(graph, input, &outputs)?;
        let backend = WgpuBackend::new()?.with_max_in_flight(capacity)?;
        Ok(Self {
            executor: Executor::new(backend),
            compiled_plan,
            pending: VecDeque::new(),
            pending_output_batches: VecDeque::new(),
            input_pool: Vec::new(),
            capacity,
            temporal: None,
            buffer_output: None,
            output_bindings: outputs,
            output_ranges,
            host_staged: false,
        })
    }

    /// Creates a bounded session for a graph containing one host-staged external operation.
    ///
    /// This mode uses the existing wgpu backend and segmented executor. It performs explicit
    /// image/tensor readback and upload copies around the external provider and does not claim
    /// provider-native or zero-copy execution.
    pub fn new_host_staged(
        graph: RenderGraph,
        input: motionforge_gpu::TextureId,
        output: motionforge_gpu::TextureId,
        capacity: usize,
    ) -> Result<Self, ProcessingSessionError> {
        if capacity == 0 {
            return Err(ProcessingSessionError::QueueFull { capacity });
        }
        let (compiled_plan, _) = Self::compile_host_staged_plan(graph, input, output)?;
        let backend = WgpuBackend::new()?.with_max_in_flight(capacity)?;
        let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
            "output",
            OutputResource::Texture(output),
        )])
        .expect("single output binding has a valid name");
        Ok(Self {
            executor: Executor::new(backend),
            compiled_plan,
            pending: VecDeque::new(),
            pending_output_batches: VecDeque::new(),
            input_pool: Vec::new(),
            capacity,
            temporal: None,
            buffer_output: None,
            output_bindings: outputs,
            output_ranges: vec![None],
            host_staged: true,
        })
    }

    /// Compiles a neutral graph for the selected input and output resources.
    pub fn new(
        graph: RenderGraph,
        input: motionforge_gpu::TextureId,
        output: motionforge_gpu::TextureId,
        capacity: usize,
    ) -> Result<Self, ProcessingSessionError> {
        let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
            "output",
            OutputResource::Texture(output),
        )])
        .expect("single output binding has a valid name");
        Self::new_outputs(graph, input, outputs, capacity).map_err(map_legacy_output_binding_error)
    }

    /// Creates a bounded session whose typed result is an asynchronous storage-buffer readback.
    ///
    /// This is a single-output session: it accepts one texture upload per submission and returns
    /// one [`BufferReadback`]. The graph is encoded, dispatched, copied to staging, and submitted
    /// once per call to [`Self::submit_buffer`].
    pub fn new_buffer_output(
        graph: RenderGraph,
        input: motionforge_gpu::TextureId,
        output: BufferId,
        range: BufferRange,
        capacity: usize,
    ) -> Result<Self, ProcessingSessionError> {
        let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
            "output",
            OutputResource::Buffer(output),
        )])
        .expect("single output binding has a valid name");
        let mut session = Self::new_outputs(graph, input, outputs, capacity)?;
        let descriptor = session
            .compiled_plan
            .plan
            .buffers()
            .iter()
            .find(|resource| resource.id == output)
            .expect("validated buffer output")
            .desc;
        range.validate(descriptor)?;
        if range.size == 0 || !range.offset.is_multiple_of(4) || !range.size.is_multiple_of(4) {
            return Err(ProcessingSessionError::BufferReadbackAlignment {
                offset: range.offset,
                size: range.size,
            });
        }
        session.output_ranges[0] = Some(range);
        session.buffer_output = Some(BufferOutputSelection {
            buffer: output,
            descriptor,
            range,
        });
        Ok(session)
    }

    /// Creates a bounded temporal graph session with GPU-resident history.
    pub fn new_temporal(
        graph: RenderGraph,
        input: motionforge_gpu::TextureId,
        output: motionforge_gpu::TextureId,
        capacity: usize,
        frame_duration: Option<f64>,
        timestamp_tolerance: f64,
        requirements: TemporalRequirements,
    ) -> Result<Self, ProcessingSessionError> {
        Self::validate_temporal_options(capacity, requirements)?;
        let (compiled_plan, _) = Self::compile_plan(graph, input, output, true)?;
        let history_texture = compiled_plan
            .plan
            .history_textures()
            .first()
            .copied()
            .ok_or(ProcessingSessionError::TemporalConfiguration {
                reason: TemporalConfigurationError::HistoryCountMustBeOne,
            })?;
        let backend = WgpuBackend::new()?.with_max_in_flight(capacity)?;
        let history_desc = compiled_plan
            .plan
            .textures()
            .iter()
            .find(|resource| resource.id == history_texture)
            .expect("validated history texture")
            .desc;
        let temporal = GpuTemporalSession::new(
            &backend,
            history_desc,
            1,
            frame_duration,
            timestamp_tolerance,
            requirements,
        )?;
        Ok(Self {
            executor: Executor::new(backend),
            compiled_plan,
            pending: VecDeque::new(),
            pending_output_batches: VecDeque::new(),
            input_pool: Vec::new(),
            capacity,
            temporal: Some(TemporalRuntime {
                session: temporal,
                history_texture,
            }),
            buffer_output: None,
            output_bindings: GraphOutputs::try_new(vec![OutputBinding::new(
                "output",
                OutputResource::Texture(output),
            )])
            .expect("single output binding has a valid name"),
            output_ranges: vec![None],
            host_staged: false,
        })
    }

    /// Returns the maximum number of submissions that may be in flight.
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the number of frames waiting for ordered completion.
    pub fn pending_len(&self) -> usize {
        self.pending.len() + self.pending_output_batches.len()
    }

    /// Returns the selected buffer output contract for a buffer-output session.
    pub fn buffer_output(&self) -> Option<(BufferId, BufferDesc, BufferRange)> {
        self.buffer_output
            .map(|selection| (selection.buffer, selection.descriptor, selection.range))
    }

    /// Returns the logical texture selected for readback.
    pub const fn output_texture(&self) -> motionforge_gpu::TextureId {
        self.compiled_plan.output
    }

    /// Returns the descriptor of the logical texture selected for readback.
    pub const fn output_descriptor(&self) -> TextureDesc {
        self.compiled_plan.output_desc
    }

    fn output_readback_requests(
        &self,
    ) -> Result<Vec<OutputReadbackRequest>, ProcessingSessionError> {
        self.output_bindings
            .bindings()
            .iter()
            .zip(self.output_ranges.iter())
            .map(|(binding, range)| match binding.resource {
                OutputResource::Texture(texture) => {
                    let descriptor = self
                        .compiled_plan
                        .plan
                        .textures()
                        .iter()
                        .find(|resource| resource.id == texture)
                        .ok_or(GraphError::UnknownTexture { texture })?
                        .desc;
                    Ok(OutputReadbackRequest::Texture {
                        texture,
                        width: descriptor.extent.width,
                        height: descriptor.extent.height,
                    })
                }
                OutputResource::Buffer(buffer) => {
                    let range = range.ok_or(ProcessingSessionError::UnsupportedCapability {
                        capability: SessionCapability::BufferReadback,
                    })?;
                    Ok(OutputReadbackRequest::Buffer {
                        buffer,
                        range: range.offset..range.offset + range.size,
                    })
                }
                OutputResource::Tensor(_) | OutputResource::External(_) => {
                    Err(ProcessingSessionError::UnsupportedCapability {
                        capability: SessionCapability::Tensors,
                    })
                }
            })
            .collect()
    }

    fn pending_output_readbacks(
        output_bindings: &GraphOutputs,
        plan: &motionforge_gpu::RenderPlan,
        tickets: Vec<OutputReadbackTicket>,
    ) -> Result<Vec<PendingOutputReadback>, ProcessingSessionError> {
        if tickets.len() != output_bindings.bindings().len() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::MultiOutput,
            });
        }
        output_bindings
            .bindings()
            .iter()
            .cloned()
            .zip(tickets)
            .map(
                |(binding, ticket)| match (binding.resource.clone(), ticket) {
                    (OutputResource::Texture(texture), OutputReadbackTicket::Texture(ticket)) => {
                        let descriptor = plan
                            .textures()
                            .iter()
                            .find(|resource| resource.id == texture)
                            .ok_or(GraphError::UnknownTexture { texture })?
                            .desc;
                        Ok(PendingOutputReadback::Texture {
                            binding,
                            descriptor,
                            ticket: OutputReadbackTicket::Texture(ticket),
                        })
                    }
                    (OutputResource::Buffer(_), OutputReadbackTicket::Buffer(ticket)) => {
                        Ok(PendingOutputReadback::Buffer {
                            binding,
                            ticket: OutputReadbackTicket::Buffer(ticket),
                        })
                    }
                    _ => Err(ProcessingSessionError::UnsupportedCapability {
                        capability: SessionCapability::Buffers,
                    }),
                },
            )
            .collect()
    }

    /// Starts one frame execution for every configured output with an asynchronous GPU submission.
    pub fn submit_outputs(
        &mut self,
        descriptor: FrameDesc,
        pixels: Vec<u8>,
    ) -> Result<(), ProcessingSessionError> {
        if self.host_staged {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::ExternalExecution,
            });
        }
        if self.temporal.is_some() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::TemporalHistory,
            });
        }
        if self.pending_output_batches.len() >= self.capacity {
            return Err(ProcessingSessionError::QueueFull {
                capacity: self.capacity,
            });
        }
        let input_desc = self
            .compiled_plan
            .plan
            .textures()
            .iter()
            .find(|resource| resource.id == self.compiled_plan.input)
            .map(|resource| resource.desc)
            .ok_or(GraphError::UnknownTexture {
                texture: self.compiled_plan.input,
            })
            .map_err(ProcessingSessionError::from)?;
        Self::validate_frame(&descriptor, pixels.len(), input_desc)?;
        let previous_pixels = self
            .compiled_plan
            .plan
            .replace_upload(self.compiled_plan.input, pixels.clone())?;
        self.input_pool.push(previous_pixels);

        let runtime_region_index = match self.compiled_plan.plan.runtime_repeat_regions().len() {
            0 => None,
            1 => Some(0),
            _ => {
                return Err(ProcessingSessionError::UnsupportedCapability {
                    capability: SessionCapability::MultipleRuntimeRepeatRegions,
                });
            }
        };
        let mut requests = Vec::with_capacity(
            self.output_bindings.bindings().len() + usize::from(runtime_region_index.is_some()),
        );
        for (binding, range) in self
            .output_bindings
            .bindings()
            .iter()
            .zip(self.output_ranges.iter())
        {
            match binding.resource {
                OutputResource::Texture(texture) => {
                    let descriptor = self
                        .compiled_plan
                        .plan
                        .textures()
                        .iter()
                        .find(|resource| resource.id == texture)
                        .expect("validated output texture")
                        .desc;
                    requests.push(OutputReadbackRequest::Texture {
                        texture,
                        width: descriptor.extent.width,
                        height: descriptor.extent.height,
                    });
                }
                OutputResource::Buffer(buffer) => requests.push(OutputReadbackRequest::Buffer {
                    buffer,
                    range: range.expect("validated buffer output range").offset
                        ..range.expect("validated buffer output range").offset
                            + range.expect("validated buffer output range").size,
                }),
                OutputResource::Tensor(_) | OutputResource::External(_) => {
                    return Err(ProcessingSessionError::UnsupportedCapability {
                        capability: SessionCapability::Tensors,
                    });
                }
            }
        }
        if let Some(index) = runtime_region_index {
            let region = &self.compiled_plan.plan.runtime_repeat_regions()[index];
            requests.push(OutputReadbackRequest::Buffer {
                buffer: region.condition_buffer,
                range: region.condition_offset..region.condition_offset + 4,
            });
        }
        let (submission, tickets) = self.executor.backend_mut().execute_with_output_readbacks(
            &descriptor,
            &self.compiled_plan.plan,
            &requests,
        )?;
        let mut readbacks = Vec::with_capacity(tickets.len());
        let mut output_bytes = 0u64;
        for (index, ticket) in tickets.into_iter().enumerate() {
            if index == self.output_bindings.bindings().len() {
                output_bytes = output_bytes.saturating_add(4);
                readbacks.push(PendingOutputReadback::RuntimeStatus {
                    ticket: match ticket {
                        OutputReadbackTicket::Buffer(ticket) => {
                            OutputReadbackTicket::Buffer(ticket)
                        }
                        OutputReadbackTicket::Texture(_) => {
                            return Err(ProcessingSessionError::UnsupportedCapability {
                                capability: SessionCapability::Buffers,
                            });
                        }
                    },
                });
                continue;
            }
            let binding = &self.output_bindings.bindings()[index];
            match (&binding.resource, ticket) {
                (OutputResource::Texture(texture), OutputReadbackTicket::Texture(ticket)) => {
                    let texture_descriptor = self
                        .compiled_plan
                        .plan
                        .textures()
                        .iter()
                        .find(|resource| resource.id == *texture)
                        .expect("validated output texture")
                        .desc;
                    output_bytes = output_bytes
                        .saturating_add(texture_descriptor.byte_size().unwrap_or_default() as u64);
                    readbacks.push(PendingOutputReadback::Texture {
                        binding: binding.clone(),
                        descriptor: texture_descriptor,
                        ticket: OutputReadbackTicket::Texture(ticket),
                    });
                }
                (OutputResource::Buffer(buffer), OutputReadbackTicket::Buffer(ticket)) => {
                    let buffer_descriptor = self
                        .compiled_plan
                        .plan
                        .buffers()
                        .iter()
                        .find(|resource| resource.id == *buffer)
                        .expect("validated output buffer")
                        .desc;
                    output_bytes = output_bytes.saturating_add(
                        self.output_ranges
                            .iter()
                            .find_map(|range| range.as_ref())
                            .map(|range| range.size)
                            .unwrap_or(buffer_descriptor.size),
                    );
                    readbacks.push(PendingOutputReadback::Buffer {
                        binding: binding.clone(),
                        ticket: OutputReadbackTicket::Buffer(ticket),
                    });
                }
                _ => {
                    return Err(ProcessingSessionError::UnsupportedCapability {
                        capability: SessionCapability::Buffers,
                    });
                }
            }
        }
        let mut report = ExecutionReport::unavailable();
        report.submissions = ReportValue::Available(1);
        report.host_input_bytes = ReportValue::Available(pixels.len() as u64);
        report.host_output_bytes = ReportValue::Available(output_bytes);
        report.gpu_copy_count = ReportValue::Available(readbacks.len());
        let runtime_repeats_remaining = runtime_region_index
            .map(|index| self.compiled_plan.plan.runtime_repeat_regions()[index].maximum_repeats)
            .unwrap_or(0);
        self.pending_output_batches.push_back(PendingOutputBatch {
            descriptor,
            submission,
            values: (0..readbacks.len()).map(|_| None).collect(),
            readbacks,
            report,
            submission_ready: false,
            runtime_region_index,
            runtime_repeats_remaining,
            runtime_slot_leased: runtime_region_index.is_some(),
        });
        Ok(())
    }

    /// Polls the oldest unified output batch.
    ///
    /// This returns immediately while readbacks are pending. Runtime repeat regions advance one
    /// bounded GPU submission per poll and never wait synchronously for convergence.
    pub fn poll_outputs_completed(
        &mut self,
    ) -> Result<Option<GraphOutputBatch>, ProcessingSessionError> {
        if self.pending_output_batches.is_empty() {
            return Ok(None);
        }
        let runtime_requests = self.output_readback_requests()?;
        let Some(front) = self.pending_output_batches.front_mut() else {
            return Ok(None);
        };
        if !front.submission_ready {
            front.submission_ready =
                self.executor.poll_submission(&mut front.submission)? == SubmissionStatus::Ready;
        }
        for index in 0..front.readbacks.len() {
            if front.values[index].is_some() {
                continue;
            }
            let result = match &mut front.readbacks[index] {
                PendingOutputReadback::Texture { ticket, .. }
                | PendingOutputReadback::Buffer { ticket, .. }
                | PendingOutputReadback::RuntimeStatus { ticket } => {
                    self.executor.backend_mut().poll_output_readback(ticket)
                }
            }?;
            if let Some(value) = result {
                front.values[index] = Some(match value {
                    OutputReadback::Texture(pixels) => GraphOutputValue::Texture {
                        descriptor: match &front.readbacks[index] {
                            PendingOutputReadback::Texture { descriptor, .. } => *descriptor,
                            PendingOutputReadback::Buffer { .. }
                            | PendingOutputReadback::RuntimeStatus { .. } => unreachable!(),
                        },
                        pixels,
                    },
                    OutputReadback::Buffer(readback) => GraphOutputValue::Buffer(readback),
                });
            }
        }
        if !front.submission_ready || front.values.iter().any(Option::is_none) {
            return Ok(None);
        }
        if let Some(region_index) = front.runtime_region_index {
            let status_index = front.readbacks.len() - 1;
            let status = match front.values[status_index]
                .as_ref()
                .expect("completed runtime status exists")
            {
                GraphOutputValue::Buffer(readback) => {
                    let bytes = readback.as_bytes();
                    u32::from_ne_bytes(bytes[..4].try_into().expect("four-byte status word"))
                }
                GraphOutputValue::Texture { .. } => unreachable!("runtime status is a buffer"),
            };
            if status == 1 {
                if front.runtime_repeats_remaining == 0 {
                    self.executor
                        .backend_mut()
                        .release_runtime_slot(&front.submission);
                    self.pending_output_batches.pop_front();
                    return Err(WgpuBackendError::RuntimeRepeatLimitExceeded.into());
                }
                let region = &self.compiled_plan.plan.runtime_repeat_regions()[region_index];
                let chunks = u64::from(region.chunks_per_submission)
                    .min(front.runtime_repeats_remaining) as u32;
                let (submission, ticket) =
                    self.executor.backend_mut().submit_runtime_repeat_group(
                        &front.descriptor,
                        &self.compiled_plan.plan,
                        region_index,
                        &front.submission,
                        chunks,
                    )?;
                front.runtime_repeats_remaining -= u64::from(chunks);
                front.submission = submission;
                front.submission_ready = false;
                front.readbacks = vec![PendingOutputReadback::RuntimeStatus { ticket }];
                front.values = vec![None];
                if let ReportValue::Available(submissions) = front.report.submissions {
                    front.report.submissions =
                        ReportValue::Available(submissions.saturating_add(1));
                }
                if let ReportValue::Available(copies) = front.report.gpu_copy_count {
                    front.report.gpu_copy_count = ReportValue::Available(copies.saturating_add(1));
                }
                return Ok(None);
            } else {
                let status_only = front.readbacks.len() == 1
                    && matches!(
                        front.readbacks[0],
                        PendingOutputReadback::RuntimeStatus { .. }
                    );
                if status_only {
                    let (submission, tickets) =
                        self.executor.backend_mut().submit_runtime_repeat_suffix(
                            &front.descriptor,
                            &self.compiled_plan.plan,
                            region_index,
                            &front.submission,
                            &runtime_requests,
                        )?;
                    front.submission = submission;
                    front.submission_ready = false;
                    front.readbacks = Self::pending_output_readbacks(
                        &self.output_bindings,
                        &self.compiled_plan.plan,
                        tickets,
                    )?;
                    front.values = (0..front.readbacks.len()).map(|_| None).collect();
                    front.runtime_region_index = None;
                    if let ReportValue::Available(submissions) = front.report.submissions {
                        front.report.submissions =
                            ReportValue::Available(submissions.saturating_add(1));
                    }
                    if let ReportValue::Available(copies) = front.report.gpu_copy_count {
                        front.report.gpu_copy_count =
                            ReportValue::Available(copies.saturating_add(runtime_requests.len()));
                    }
                    return Ok(None);
                }
                self.executor
                    .backend_mut()
                    .release_runtime_slot(&front.submission);
                front.runtime_slot_leased = false;
            }
            if !front.runtime_slot_leased {
                front.runtime_region_index = None;
            }
        } else if front.runtime_slot_leased {
            self.executor
                .backend_mut()
                .release_runtime_slot(&front.submission);
            front.runtime_slot_leased = false;
        }
        let mut completed = self
            .pending_output_batches
            .pop_front()
            .expect("front output batch exists");
        let outputs = completed
            .readbacks
            .into_iter()
            .enumerate()
            .filter_map(|(index, readback)| {
                if matches!(readback, PendingOutputReadback::RuntimeStatus { .. }) {
                    return None;
                }
                let value = completed.values[index]
                    .take()
                    .expect("completed output value exists");
                let (name, resource) = match readback {
                    PendingOutputReadback::Texture { binding, .. }
                    | PendingOutputReadback::Buffer { binding, .. } => {
                        (binding.name, binding.resource)
                    }
                    PendingOutputReadback::RuntimeStatus { .. } => unreachable!(),
                };
                Some(GraphOutput {
                    name,
                    resource,
                    value,
                })
            })
            .collect();
        Ok(Some(GraphOutputBatch {
            descriptor: completed.descriptor,
            outputs,
            report: completed.report,
        }))
    }

    /// Submits one texture input to the selected buffer output without waiting for completion.
    pub fn submit_buffer(
        &mut self,
        descriptor: FrameDesc,
        pixels: Vec<u8>,
    ) -> Result<(), ProcessingSessionError> {
        if self.buffer_output.is_none() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::Buffers,
            });
        }
        self.submit_outputs(descriptor, pixels)
    }

    /// Submits a borrowed texture input to the selected buffer output.
    pub fn submit_buffer_borrowed(
        &mut self,
        descriptor: FrameDesc,
        pixels: &[u8],
    ) -> Result<(), ProcessingSessionError> {
        let mut buffer = self.acquire_input_buffer(pixels.len());
        buffer.clear();
        buffer.extend_from_slice(pixels);
        self.submit_buffer(descriptor, buffer)
    }

    /// Polls the oldest buffer output in submission order.
    pub fn poll_buffer_completed(
        &mut self,
    ) -> Result<Option<(FrameDesc, BufferReadback)>, ProcessingSessionError> {
        if self.buffer_output.is_none() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::Buffers,
            });
        }
        let Some(batch) = self.poll_outputs_completed()? else {
            return Ok(None);
        };
        let descriptor = batch.descriptor;
        let output = batch
            .outputs
            .into_iter()
            .find_map(|output| match output.value {
                GraphOutputValue::Buffer(readback) => Some(readback),
                GraphOutputValue::Texture { .. } => None,
            })
            .expect("buffer session has a buffer output");
        Ok(Some((descriptor, output)))
    }

    /// Processes one texture input and waits for its typed buffer output.
    pub fn process_buffer(
        &mut self,
        descriptor: FrameDesc,
        pixels: Vec<u8>,
    ) -> Result<(FrameDesc, BufferReadback), ProcessingSessionError> {
        self.submit_buffer(descriptor, pixels)?;
        loop {
            if let Some(output) = self.poll_buffer_completed()? {
                return Ok(output);
            }
            std::thread::yield_now();
        }
    }

    /// Drains all pending buffer outputs in submission order.
    pub fn finish_buffer_output(
        &mut self,
    ) -> Result<Vec<(FrameDesc, BufferReadback)>, ProcessingSessionError> {
        if self.buffer_output.is_none() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::Buffers,
            });
        }
        let mut completed = Vec::with_capacity(self.pending_output_batches.len());
        while !self.pending_output_batches.is_empty() {
            if let Some(output) = self.poll_buffer_completed()? {
                completed.push(output);
            } else {
                std::thread::yield_now();
            }
        }
        Ok(completed)
    }

    /// Validates a frame against a graph input without requiring a backend or session instance.
    pub fn validate_frame(
        descriptor: &FrameDesc,
        pixels_len: usize,
        expected: TextureDesc,
    ) -> Result<(), ProcessingSessionError> {
        let expected_len =
            descriptor
                .image
                .byte_size()
                .ok_or(ProcessingSessionError::InputLength {
                    expected: usize::MAX,
                    actual: pixels_len,
                })?;
        if pixels_len != expected_len {
            return Err(ProcessingSessionError::InputLength {
                expected: expected_len,
                actual: pixels_len,
            });
        }
        if expected != descriptor.image {
            return Err(ProcessingSessionError::InputDescriptorMismatch {
                expected,
                actual: descriptor.image,
            });
        }
        Ok(())
    }

    /// Returns a reusable host upload buffer with at least `len` bytes of capacity.
    pub fn acquire_input_buffer(&mut self, len: usize) -> Vec<u8> {
        self.input_pool
            .iter()
            .position(|buffer| buffer.capacity() >= len)
            .map(|index| self.input_pool.swap_remove(index))
            .unwrap_or_else(|| Vec::with_capacity(len))
    }

    /// Submits a borrowed frame while reusing the session's upload allocation.
    pub fn submit_borrowed(
        &mut self,
        descriptor: FrameDesc,
        pixels: &[u8],
    ) -> Result<(), ProcessingSessionError> {
        let mut buffer = self.acquire_input_buffer(pixels.len());
        buffer.clear();
        buffer.extend_from_slice(pixels);
        self.submit(descriptor, buffer)
    }

    /// Submits one frame without waiting for GPU completion.
    pub fn submit(
        &mut self,
        descriptor: FrameDesc,
        pixels: Vec<u8>,
    ) -> Result<(), ProcessingSessionError> {
        if self.host_staged {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::ExternalExecution,
            });
        }
        if self.temporal.is_none() {
            if self.buffer_output.is_some() {
                return Err(ProcessingSessionError::UnsupportedCapability {
                    capability: SessionCapability::BufferReadback,
                });
            }
            return self.submit_outputs(descriptor, pixels);
        }
        if self.buffer_output.is_some() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::BufferReadback,
            });
        }
        if self.pending.len() >= self.capacity {
            return Err(ProcessingSessionError::QueueFull {
                capacity: self.capacity,
            });
        }
        let input_desc = self
            .compiled_plan
            .plan
            .textures()
            .iter()
            .find(|resource| resource.id == self.compiled_plan.input)
            .map(|resource| resource.desc)
            .ok_or(GraphError::UnknownTexture {
                texture: self.compiled_plan.input,
            })?;
        Self::validate_frame(&descriptor, pixels.len(), input_desc)?;
        let previous_pixels = self
            .compiled_plan
            .plan
            .replace_upload(self.compiled_plan.input, pixels)
            .map_err(ProcessingSessionError::from)?;
        self.input_pool.push(previous_pixels);
        let (submission, readback, history_slot, temporal) = if let Some(runtime) =
            self.temporal.as_mut()
        {
            let history_texture = runtime.history_texture;
            let backend = self.executor.backend_mut();
            let (action, bound) = runtime
                .session
                .prepare(backend, history_texture, descriptor)?;
            let generation = runtime.session.generation();
            let history = runtime.session.history_mut();
            let (submission, readback, slot) = backend.execute_temporal_with_readback(
                &descriptor,
                &self.compiled_plan.plan,
                self.compiled_plan.output,
                (
                    self.compiled_plan.output_desc.extent.width,
                    self.compiled_plan.output_desc.extent.height,
                ),
                TemporalExecution {
                    history,
                    history_texture,
                    seed_from_input: !bound,
                    input_texture: self.compiled_plan.input,
                },
            )?;
            (
                submission,
                readback,
                Some(slot),
                Some(TemporalFrameReport { action, generation }),
            )
        } else {
            let (submission, readback) = self.executor.backend_mut().execute_with_readback(
                &descriptor,
                &self.compiled_plan.plan,
                self.compiled_plan.output,
                self.compiled_plan.output_desc.extent.width,
                self.compiled_plan.output_desc.extent.height,
            )?;
            (submission, readback, None, None)
        };
        let output_descriptor = FrameDesc {
            image: self.compiled_plan.output_desc,
            color: descriptor.color,
            timestamp: descriptor.timestamp,
            index: descriptor.index,
        };
        self.pending.push_back(PendingFrame {
            descriptor: output_descriptor,
            submission,
            readback,
            pixels: None,
            submission_ready: false,
            history_slot,
            temporal,
        });
        Ok(())
    }

    /// Polls the oldest frame and returns it after GPU completion and readback.
    pub fn poll_completed(&mut self) -> Result<Option<ProcessedFrame>, ProcessingSessionError> {
        if self.temporal.is_none() {
            if self.buffer_output.is_some() {
                return Err(ProcessingSessionError::UnsupportedCapability {
                    capability: SessionCapability::BufferReadback,
                });
            }
            let Some(batch) = self.poll_outputs_completed()? else {
                return Ok(None);
            };
            let descriptor = batch.descriptor;
            let (output_descriptor, output) = batch
                .outputs
                .into_iter()
                .find_map(|output| match output.value {
                    GraphOutputValue::Texture { descriptor, pixels } => Some((descriptor, pixels)),
                    GraphOutputValue::Buffer(_) => None,
                })
                .expect("texture session has a texture output");
            return Ok(Some(ProcessedFrame {
                descriptor: FrameDesc {
                    image: output_descriptor,
                    ..descriptor
                },
                pixels: output,
                temporal: None,
            }));
        }
        if self.buffer_output.is_some() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::BufferReadback,
            });
        }
        let Some(front) = self.pending.front_mut() else {
            return Ok(None);
        };
        if !front.submission_ready {
            front.submission_ready =
                self.executor.poll_submission(&mut front.submission)? == SubmissionStatus::Ready;
        }
        if front.pixels.is_none() {
            front.pixels = self
                .executor
                .backend_mut()
                .poll_readback(&mut front.readback)?;
        }
        if front.pixels.is_none() || !front.submission_ready {
            return Ok(None);
        }
        let completed = self.pending.pop_front().expect("front exists");
        let actual = completed.pixels.as_ref().map_or(0, Vec::len);
        let expected =
            completed
                .descriptor
                .image
                .byte_size()
                .ok_or(ProcessingSessionError::OutputLength {
                    expected: usize::MAX,
                    actual,
                })?;
        if actual != expected {
            return Err(ProcessingSessionError::OutputLength { expected, actual });
        }
        if let (Some(runtime), Some(slot)) = (self.temporal.as_mut(), completed.history_slot) {
            runtime.session.publish(slot);
        }
        Ok(Some(ProcessedFrame {
            descriptor: completed.descriptor,
            pixels: completed.pixels.expect("completed readback exists"),
            temporal: completed.temporal,
        }))
    }

    /// Processes one frame synchronously through the graph session.
    pub fn process(
        &mut self,
        descriptor: FrameDesc,
        pixels: Vec<u8>,
    ) -> Result<ProcessedFrame, ProcessingSessionError> {
        self.submit(descriptor, pixels)?;
        loop {
            if let Some(frame) = self.poll_completed()? {
                return Ok(frame);
            }
            std::thread::yield_now();
        }
    }

    /// Processes one frame through the bounded host-staged external graph runtime.
    ///
    /// The caller owns the statically selected external executor. GraphSession owns the wgpu
    /// backend and uses the same backend for the GPU prefix, tensor readback, tensor upload, and
    /// GPU suffix. The final image is read back synchronously after the suffix completes. This is
    /// deliberately a separate method because host staging is a synchronization boundary and
    /// cannot preserve the ordinary asynchronous texture-only queue semantics.
    pub fn process_host_staged<E>(
        &mut self,
        descriptor: FrameDesc,
        pixels: Vec<u8>,
        external: &mut E,
    ) -> Result<(ProcessedFrame, SegmentedExecutionReport), HostStagedProcessingError<E::Error>>
    where
        E: motionforge_gpu::ExternalPassExecutor,
    {
        if !self.host_staged {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::ExternalExecution,
            }
            .into());
        }
        if self.pending_len() != 0 {
            return Err(ProcessingSessionError::QueueFull {
                capacity: self.capacity,
            }
            .into());
        }
        let input_desc = self
            .compiled_plan
            .plan
            .textures()
            .iter()
            .find(|resource| resource.id == self.compiled_plan.input)
            .map(|resource| resource.desc)
            .ok_or(GraphError::UnknownTexture {
                texture: self.compiled_plan.input,
            })
            .map_err(ProcessingSessionError::from)?;
        Self::validate_frame(&descriptor, pixels.len(), input_desc)?;
        let previous_pixels = self
            .compiled_plan
            .plan
            .replace_upload(self.compiled_plan.input, pixels)
            .map_err(ProcessingSessionError::from)?;
        self.input_pool.push(previous_pixels);

        let output_tensor = self
            .compiled_plan
            .plan
            .tensor_conversions()
            .iter()
            .find(|conversion| {
                conversion.kind == motionforge_gpu::TensorConversionKind::ImageToTensor
                    && conversion.texture == self.compiled_plan.output
            })
            .map(|conversion| conversion.tensor)
            .expect("host-staged preflight requires a final image-to-tensor conversion");
        let mut bridge = WgpuHostTensorBridge::new();
        let (report, host_outputs) = {
            let backend = self.executor.backend_mut();
            let mut segmented = SegmentedExecutor::new(backend, external);
            segmented
                .execute_host_staged_with_bridge(&descriptor, &self.compiled_plan.plan, &mut bridge)
                .map_err(|error| HostStagedProcessingError::Segmented(Box::new(error)))?
        };
        let Some(output_payload) = host_outputs
            .into_iter()
            .find(|payload| payload.tensor() == output_tensor)
        else {
            return Err(HostStagedProcessingError::Segmented(Box::new(
                SegmentedExecutionError::MissingHostTensor {
                    tensor: output_tensor,
                    report,
                },
            )));
        };
        let pixels = output_payload.bytes().to_vec();
        let output_descriptor = FrameDesc {
            image: self.compiled_plan.output_desc,
            color: descriptor.color,
            timestamp: descriptor.timestamp,
            index: descriptor.index,
        };
        let expected =
            output_descriptor
                .image
                .byte_size()
                .ok_or(ProcessingSessionError::OutputLength {
                    expected: usize::MAX,
                    actual: pixels.len(),
                })?;
        if pixels.len() != expected {
            return Err(ProcessingSessionError::OutputLength {
                expected,
                actual: pixels.len(),
            }
            .into());
        }
        Ok((
            ProcessedFrame {
                descriptor: output_descriptor,
                pixels,
                temporal: None,
            },
            report,
        ))
    }

    /// Processes an owned frame while preserving its index and presentation timestamp.
    pub fn process_frame(&mut self, frame: Frame) -> Result<Frame, ProcessingSessionError> {
        self.submit(frame.descriptor(), frame.image.pixels)?;
        loop {
            if let Some(processed) = self.poll_completed()? {
                return processed_to_frame(processed);
            }
            std::thread::yield_now();
        }
    }

    /// Processes a finite frame batch with bounded in-flight GPU work and ordered results.
    pub fn process_frames<I>(&mut self, frames: I) -> Result<Vec<Frame>, ProcessingSessionError>
    where
        I: IntoIterator<Item = Frame>,
    {
        let mut outputs = Vec::new();
        for frame in frames {
            while self.pending_len() >= self.capacity {
                if let Some(processed) = self.poll_completed()? {
                    outputs.push(processed_to_frame(processed)?);
                } else {
                    std::thread::yield_now();
                }
            }
            self.submit(frame.descriptor(), frame.image.pixels)?;
            if let Some(processed) = self.poll_completed()? {
                outputs.push(processed_to_frame(processed)?);
            }
        }
        for processed in self.finish()? {
            outputs.push(processed_to_frame(processed)?);
        }
        Ok(outputs)
    }

    /// Processes frames incrementally and forwards completed results to a caller-owned sink.
    pub fn process_stream<I, F>(
        &mut self,
        frames: I,
        mut sink: F,
    ) -> Result<(), ProcessingSessionError>
    where
        I: IntoIterator<Item = Frame>,
        F: FnMut(Frame) -> Result<(), ProcessingSessionError>,
    {
        for frame in frames {
            while self.pending_len() >= self.capacity {
                if let Some(processed) = self.poll_completed()? {
                    sink(processed_to_frame(processed)?)?;
                } else {
                    std::thread::yield_now();
                }
            }
            self.submit(frame.descriptor(), frame.image.pixels)?;
            if let Some(processed) = self.poll_completed()? {
                sink(processed_to_frame(processed)?)?;
            }
        }
        for processed in self.finish()? {
            sink(processed_to_frame(processed)?)?;
        }
        Ok(())
    }

    /// Drains all in-flight frames in submission order.
    pub fn finish(&mut self) -> Result<Vec<ProcessedFrame>, ProcessingSessionError> {
        if self.buffer_output.is_some() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::BufferReadback,
            });
        }
        let mut completed = Vec::with_capacity(self.pending_len());
        while self.pending_len() != 0 {
            if let Some(frame) = self.poll_completed()? {
                completed.push(frame);
            } else {
                std::thread::yield_now();
            }
        }
        Ok(completed)
    }
}

fn supports_graph_session_format(format: motionforge_core::PixelFormat) -> bool {
    matches!(
        format,
        motionforge_core::PixelFormat::Rgba8
            | motionforge_core::PixelFormat::Rgba16Float
            | motionforge_core::PixelFormat::Rgba32Float
    )
}

fn map_legacy_output_binding_error(error: ProcessingSessionError) -> ProcessingSessionError {
    match error {
        ProcessingSessionError::OutputBinding(OutputBindingError::UnknownTexture { texture }) => {
            ProcessingSessionError::Graph(GraphError::UnknownTexture { texture })
        }
        ProcessingSessionError::OutputBinding(OutputBindingError::TextureNotProduced {
            texture,
        }) => ProcessingSessionError::Graph(GraphError::OutputNotProduced { texture }),
        error => error,
    }
}

fn processed_to_frame(processed: ProcessedFrame) -> Result<Frame, ProcessingSessionError> {
    let descriptor = processed.descriptor;
    let image = ImageBuffer::from_raw(
        descriptor.image.extent.width,
        descriptor.image.extent.height,
        descriptor.image.format,
        processed.pixels,
        descriptor.color,
    )
    .map_err(|error| ProcessingSessionError::Frame(FrameError::Image(error)))?;
    Frame::new(image, descriptor.index, descriptor.timestamp).map_err(ProcessingSessionError::Frame)
}
