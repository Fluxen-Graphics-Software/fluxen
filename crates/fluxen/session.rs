use std::{
    collections::{HashMap, HashSet, VecDeque},
    error::Error,
    fmt,
    path::PathBuf,
    sync::{Arc, Weak},
};

use crate::object_marker_out_of_core_pipeline::{
    serialize_object_labels_and_collect_edge_slots, should_collect_sparse_edge_slots,
};
#[cfg(feature = "internal-candidate-tests")]
use crate::object_marker_out_of_core_session::ObjectMarkerOutOfCoreTestInjections;
use crate::{
    algorithm_nodes::ObjectMarkerOutput,
    object_marker_out_of_core_session::{
        ObjectMarkerOutOfCoreBudgetKind, ObjectMarkerOutOfCoreEvent, ObjectMarkerOutOfCoreJob,
        ObjectMarkerOutOfCoreOptions, ObjectMarkerOutOfCorePageSource,
        ObjectMarkerOutOfCorePayloadEstimate, ObjectMarkerOutOfCoreResultSink,
        ObjectMarkerOutOfCoreSessionError, ObjectMarkerOutOfCoreWatershedSolver,
        ObjectMarkerOutOfCoreWorker,
    },
    watershed_page_session::{
        ObjectWatershedPagedSession, ObjectWatershedPagedSessionError, PagedWatershedOptions,
    },
};
use fluxen_algorithms::{
    add_object_label_contour_edges_from_labels_to_graph,
    add_object_label_contour_edges_sparse_slots_to_graph,
};
use fluxen_core::{
    BufferDesc, BufferRange, BufferRangeError, BufferUsage, CancellationToken, Extent, Frame,
    FrameDesc, FrameError, ImageBuffer, PixelFormat, ResourceDimension, Roi, TemporalFrameAction,
    TemporalRequirements, TextureDesc, TextureUsage,
};
use fluxen_gpu::{
    AllocationResource, BufferId, ExecutionReport, Executor, GraphError, GraphInputs, GraphOutputs,
    GraphParameterError, GraphParameterSnapshot, InputResource, OutputBinding, OutputBindingError,
    OutputResource, Pass, RenderGraph, ReportValue, SegmentedExecutionError,
    SegmentedExecutionReport, SegmentedExecutor, SubmissionStatus,
};
use fluxen_wgpu::{
    BufferReadback, GpuTemporalSession, OutputReadback, OutputReadbackRequest,
    OutputReadbackTicket, ReadbackTicket, TemporalExecution, WgpuBackend, WgpuBackendError,
    WgpuHostTensorBridge, WgpuSubmission,
};

fn paged_object_marker_peak_gpu_payload_bytes(
    upstream_bytes: u64,
    page_bytes: u64,
    contour_bytes: u64,
) -> Result<u64, ProcessingSessionError> {
    let upstream_and_page = upstream_bytes
        .checked_add(page_bytes)
        .ok_or(ProcessingSessionError::ObjectMarkerPagedInvalidContract)?;
    let upstream_and_contours = upstream_bytes
        .checked_add(contour_bytes)
        .ok_or(ProcessingSessionError::ObjectMarkerPagedInvalidContract)?;
    Ok(upstream_and_page.max(upstream_and_contours))
}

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
    /// History, input and output textures must share a pixel layout. Usage flags may differ.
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
    buffer_stream_cursor: u64,
    buffer_stream_page_count: u64,
    buffer_stream_continuation_submissions: u64,
    buffer_stream_readback_submissions: u64,
    buffer_stream_cancel_requested: bool,
    #[cfg(feature = "internal-candidate-tests")]
    fail_next_readback_for_test: bool,
}

enum PendingOutputReadback {
    Texture {
        binding: OutputBinding,
        descriptor: TextureDesc,
        region: Option<Roi>,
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

struct BufferOutputStream {
    page_bytes: u64,
    page_lease: Option<Weak<()>>,
    terminal_events: VecDeque<BufferOutputStreamEvent>,
}

impl BufferOutputStream {
    fn new(page_bytes: u64) -> Self {
        Self {
            page_bytes,
            page_lease: None,
            terminal_events: VecDeque::new(),
        }
    }

    fn has_live_page(&mut self) -> bool {
        if self.page_lease.as_ref().and_then(Weak::upgrade).is_some() {
            return true;
        }
        self.page_lease = None;
        false
    }

    fn issue_page(
        &mut self,
        descriptor: FrameDesc,
        readback: BufferReadback,
    ) -> BufferOutputStreamEvent {
        let offset = readback.offset();
        let bytes = readback.into_bytes();
        let range = BufferRange::new(offset, bytes.len() as u64);
        let lease = Arc::new(());
        self.page_lease = Some(Arc::downgrade(&lease));
        BufferOutputStreamEvent::Page(BufferOutputPage {
            descriptor,
            range,
            bytes,
            _lease: lease,
        })
    }
}

struct BufferStreamOptions {
    page_bytes: u64,
    budget: Option<KnownPayloadBudget>,
}

struct CompiledPlan {
    plan: fluxen_gpu::RenderPlan,
    input: fluxen_gpu::TextureId,
    output: fluxen_gpu::TextureId,
    output_desc: TextureDesc,
}

enum ObjectMarkerPagedPhase {
    Ready,
    Upstream,
    Watershed {
        descriptor: FrameDesc,
        pager: Box<ObjectWatershedPagedSession>,
    },
    Contours {
        session: Box<GraphSession>,
        descriptor: FrameDesc,
    },
}

struct ObjectMarkerPagedPipeline {
    output: ObjectMarkerOutput,
    options: ObjectMarkerPagedOptions,
    phase: ObjectMarkerPagedPhase,
    cancellation: CancellationToken,
    #[cfg(all(test, feature = "internal-candidate-tests"))]
    watershed_generation_limit_for_test: Option<u32>,
    #[cfg(all(test, feature = "internal-candidate-tests"))]
    inject_page_readback_failure_for_test: bool,
}

/// The graph output selected for a [`GraphSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphSessionOutput {
    /// Logical texture read back by the session.
    pub texture: fluxen_gpu::TextureId,
    /// Descriptor of the selected logical texture after graph compilation.
    pub descriptor: TextureDesc,
}

/// Diagnostic names reported by the adapter already selected for a graph session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphAdapterIdentity {
    /// Graphics backend API selected by the runtime.
    pub backend: String,
    /// Device name reported by the selected adapter.
    pub device: String,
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
    /// Tightly packed bytes for a source-pixel region of a graph texture.
    TextureRegion {
        /// Descriptor of the complete logical texture that was read back.
        descriptor: TextureDesc,
        /// Exact top-left-origin region represented by `pixels`.
        region: Roi,
        /// Tightly packed region pixels in the texture's declared format.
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

/// Requests exact readback of a named graph texture region.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputReadbackRegion {
    /// Name of the texture output in the session's current output selection.
    pub output: String,
    /// Non-empty top-left-origin region in source texture pixel coordinates.
    pub region: Roi,
}

impl OutputReadbackRegion {
    /// Creates a regional readback request for a named output.
    pub fn new(output: impl Into<String>, region: Roi) -> Self {
        Self {
            output: output.into(),
            region,
        }
    }
}

/// A region request does not match the current session output selection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutputReadbackRegionError {
    /// The same output was configured more than once.
    DuplicateOutput {
        /// Name appearing in more than one region request.
        output: String,
    },
    /// No output with this name is selected by the session.
    UnknownOutput {
        /// Requested output name absent from the current selection.
        output: String,
    },
    /// The selected output is not a graph texture.
    NonTextureOutput {
        /// Name of the selected output that is not a texture.
        output: String,
    },
    /// The requested source-pixel region exceeds the complete texture extent.
    OutOfBounds {
        /// Name of the selected texture output.
        output: String,
        /// Requested region in source texture pixel coordinates.
        region: Roi,
        /// Complete extent of the selected texture.
        extent: fluxen_core::Extent,
    },
    /// The requested region has overflowing end coordinates.
    InvalidRegion {
        /// Name of the output whose region has overflowing coordinates.
        output: String,
    },
}

impl fmt::Display for OutputReadbackRegionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateOutput { output } => {
                write!(formatter, "output {output:?} has multiple readback regions")
            }
            Self::UnknownOutput { output } => {
                write!(formatter, "unknown output {output:?} for regional readback")
            }
            Self::NonTextureOutput { output } => {
                write!(formatter, "output {output:?} is not a texture")
            }
            Self::OutOfBounds {
                output,
                region,
                extent,
            } => write!(
                formatter,
                "readback region {region:?} for output {output:?} exceeds source extent {extent:?}"
            ),
            Self::InvalidRegion { output } => {
                write!(
                    formatter,
                    "readback region for output {output:?} is invalid"
                )
            }
        }
    }
}

impl Error for OutputReadbackRegionError {}

/// How a selected graph texture represents pixels in its original image coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphPreviewGeometry {
    /// The selected texture covers the entire original image at full resolution.
    Full,
    /// The graph prepared a texture with both image dimensions halved and rounded up.
    Half,
    /// The graph prepared a full-resolution rectangle of the original image for regional readback.
    Region {
        /// The host's requested readback rectangle in original image pixels.
        source_roi: Roi,
        /// The rectangle represented by the selected graph texture, in original image pixels.
        rendered_roi: Roi,
    },
}

/// Selects an existing graph texture and describes how to read it for preview.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphPreviewRequest {
    /// A texture owned by the graph supplied to [`GraphSession::new_for_preview`].
    pub texture: fluxen_gpu::TextureId,
    /// The selected image's full extent before a preview scale or crop, independent of the
    /// primary input frame's extent.
    pub original_extent: Extent,
    /// The coordinate mapping for the selected texture.
    pub geometry: GraphPreviewGeometry,
}

/// A preview request is inconsistent with the selected image or its declared coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphPreviewGeometryError {
    /// The original image extent is empty or has a depth other than one.
    InvalidOriginalExtent {
        /// Original image extent supplied in the preview request.
        extent: Extent,
    },
    /// A declared rectangle is empty, overflows its coordinates, or exceeds the original extent.
    InvalidRegion {
        /// Invalid rectangle in original image coordinates.
        region: Roi,
        /// Full original image extent against which the rectangle was checked.
        original_extent: Extent,
    },
    /// The requested rectangle does not fit within the rectangle prepared by the graph.
    SourceOutsideRendered {
        /// Requested readback rectangle in original image pixels.
        source_roi: Roi,
        /// Rectangle represented by the selected texture in original image pixels.
        rendered_roi: Roi,
    },
    /// The selected texture extent does not match the declared preview geometry.
    TextureExtentMismatch {
        /// Texture extent required by the declared preview geometry.
        expected: Extent,
        /// Extent of the selected graph texture.
        actual: Extent,
    },
}

impl fmt::Display for GraphPreviewGeometryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidOriginalExtent { extent } => {
                write!(
                    formatter,
                    "preview requires a nonempty 2D original extent, received {extent:?}"
                )
            }
            Self::InvalidRegion {
                region,
                original_extent,
            } => {
                write!(
                    formatter,
                    "preview region {region:?} is invalid for original extent {original_extent:?}"
                )
            }
            Self::SourceOutsideRendered {
                source_roi,
                rendered_roi,
            } => {
                write!(
                    formatter,
                    "requested preview region {source_roi:?} exceeds rendered region {rendered_roi:?}"
                )
            }
            Self::TextureExtentMismatch { expected, actual } => {
                write!(
                    formatter,
                    "preview texture extent {actual:?} differs from expected {expected:?}"
                )
            }
        }
    }
}

impl Error for GraphPreviewGeometryError {}

impl GraphPreviewRequest {
    fn validate_readback(
        self,
        texture_extent: Extent,
    ) -> Result<Option<Roi>, GraphPreviewGeometryError> {
        let Extent {
            width,
            height,
            depth,
        } = self.original_extent;
        if width == 0 || height == 0 || depth != 1 {
            return Err(GraphPreviewGeometryError::InvalidOriginalExtent {
                extent: self.original_extent,
            });
        }

        let (expected, readback) = match self.geometry {
            GraphPreviewGeometry::Full => (self.original_extent, None),
            GraphPreviewGeometry::Half => {
                (Extent::new_2d(width.div_ceil(2), height.div_ceil(2)), None)
            }
            GraphPreviewGeometry::Region {
                source_roi,
                rendered_roi,
            } => {
                for region in [source_roi, rendered_roi] {
                    if region.clipped_to(self.original_extent) != Some(region) {
                        return Err(GraphPreviewGeometryError::InvalidRegion {
                            region,
                            original_extent: self.original_extent,
                        });
                    }
                }
                let outside = GraphPreviewGeometryError::SourceOutsideRendered {
                    source_roi,
                    rendered_roi,
                };
                let local_roi = Roi {
                    x: source_roi.x.checked_sub(rendered_roi.x).ok_or(outside)?,
                    y: source_roi.y.checked_sub(rendered_roi.y).ok_or(outside)?,
                    ..source_roi
                };
                let extent = Extent::new_2d(rendered_roi.width, rendered_roi.height);
                if local_roi.clipped_to(extent) != Some(local_roi) {
                    return Err(outside);
                }
                (extent, Some(local_roi))
            }
        };
        if texture_extent != expected {
            return Err(GraphPreviewGeometryError::TextureExtentMismatch {
                expected,
                actual: texture_extent,
            });
        }
        Ok(readback)
    }
}

/// Completed outputs from one graph submission.
#[derive(Debug, PartialEq)]
pub struct GraphOutputBatch {
    /// Frame metadata retained for every output in the batch.
    pub descriptor: FrameDesc,
    /// Outputs in the exact order declared in [`GraphOutputs`].
    pub outputs: Vec<GraphOutput>,
    /// Runtime metrics for this one submission and its readbacks.
    /// For texture frame submissions, `host_input_bytes` counts the logical payload lengths of
    /// caller inputs uploaded for this batch. Graph-owned static uploads are excluded.
    pub report: ExecutionReport,
}

/// Borrowed pixels for one named texture input in a synchronized frame batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphSessionInput<'a> {
    /// Name matching the corresponding ordered [`GraphInputs`] binding.
    pub name: &'a str,
    /// Tightly packed pixel bytes for the named texture.
    pub pixels: &'a [u8],
}

/// One owned range from a paged storage-buffer graph output.
///
/// Keeping this value alive applies backpressure: the session will not schedule the next range
/// until this page is dropped.
#[derive(Debug, PartialEq)]
pub struct BufferOutputPage {
    /// Frame metadata associated with this range.
    pub descriptor: FrameDesc,
    /// Absolute byte range in the selected graph buffer.
    pub range: BufferRange,
    /// Bytes copied from the graph output buffer.
    pub bytes: Vec<u8>,
    _lease: Arc<()>,
}

/// Logical payload currently known to a [`GraphSession`] and reserved for its configured capacity.
///
/// The total combines in-flight graph resources, persistent temporal history, retained host upload
/// vector capacities, pending readback staging and output vectors, and idle backend pools. It
/// excludes queue/driver-private upload staging, allocator slack, and memory returned to the
/// caller. It is a known-payload estimate, not a physical-memory cap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KnownSessionPayloadEstimate {
    /// Known plan resources and uniforms reserved across in-flight session capacity.
    pub in_flight_plan_bytes: u64,
    /// Persistent temporal ring texture payload, counted independently from plan descriptors.
    pub temporal_history_bytes: u64,
    /// Upload capacities in the active plan, selectable source and input pool, each counted once.
    pub retained_upload_capacity_bytes: u64,
    /// Descriptor-sized GPU staging buffers still owned by pending readback tickets.
    pub active_readback_staging_bytes: u64,
    /// Capacities of readback vectors still owned by pending batches or queued stream pages.
    pub retained_host_output_capacity_bytes: u64,
    /// Known bytes currently held by idle wgpu resource pools.
    pub idle_pool_bytes: u64,
    /// Checked sum of the six reported categories.
    pub total_bytes: u64,
}

/// Per-category limits for the payload terms that a [`GraphSession`] can estimate.
///
/// The active GPU category is a conservative descriptor reservation across session capacity. It
/// may overlap resources reusable from the idle pool, so category limits are independent and the
/// report is not a physical-memory guarantee. Queue/driver-private upload staging and allocator
/// overhead remain outside these limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KnownPayloadBudget {
    /// Maximum descriptor-sized plan payload reserved across in-flight capacity.
    pub max_active_gpu_payload_bytes: u64,
    /// Maximum readback staging reservation across in-flight capacity.
    pub max_transfer_staging_bytes: u64,
    /// Maximum retained upload capacities plus worst-case pending output payloads.
    pub max_host_owned_payload_bytes: u64,
    /// Maximum known payload retained in backend idle pools.
    pub max_idle_backend_pool_payload_bytes: u64,
}

/// Pre-allocation limits for the session-owned paged Object Marker pipeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectMarkerPagedOptions {
    /// Maximum known host payload admitted by the paged pipeline, including its conservative
    /// extent-based phase bound. This is a logical payload limit, not a process-RSS cap.
    pub maximum_host_payload_bytes: u64,
    /// Existing directory in which the pager may create its uniquely owned generation files.
    pub scratch_directory: PathBuf,
    /// Maximum logical payload for the two full `u32` watershed generation files.
    ///
    /// The required size is 8 bytes per input pixel. This does not reserve physical disk blocks
    /// or bound OS page cache.
    pub maximum_scratch_payload_bytes: u64,
    /// Maximum conservative peak of simultaneously live known GPU plan payloads, excluding
    /// allocator slack and opaque driver allocations.
    pub maximum_gpu_payload_bytes: u64,
    /// Maximum transfer staging payload for any one pipeline phase.
    pub maximum_transfer_staging_bytes: u64,
}

/// Observable phase of an active paged Object Marker frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectMarkerPagedProgress {
    /// The session is ready for a new frame.
    Ready,
    /// Upstream foreground, component, and marker stages are running.
    Upstream,
    /// A watershed generation is being assembled or advanced between pages.
    Watershed,
    /// One watershed page submission is awaiting its readback.
    WatershedPageInFlight,
    /// The final label and optional contour outputs are running.
    Contours,
}

/// Scheduling and timestamp policy for a bounded temporal graph session.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemporalSessionOptions {
    /// Maximum number of temporal submissions in flight; currently must be one.
    pub capacity: usize,
    /// Optional expected frame duration in seconds.
    pub frame_duration: Option<f64>,
    /// Allowed timestamp deviation from the expected frame duration.
    pub timestamp_tolerance: f64,
    /// Temporal history and discontinuity requirements declared by the graph effect.
    pub requirements: TemporalRequirements,
}

/// Payload category that exceeded its configured [`KnownPayloadBudget`] limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KnownPayloadBudgetCategory {
    /// Conservative descriptor reservation for in-flight graph resources.
    ActiveGpu,
    /// Padded readback staging allocations.
    TransferStaging,
    /// Retained host upload and output vectors.
    HostOwned,
    /// Logical spill files owned by an out-of-core stage.
    ScratchStorage,
    /// Reusable backend resources retained after execution.
    IdleBackendPool,
}

/// A page or terminal event from a paged storage-buffer graph output.
#[derive(Debug, PartialEq)]
pub enum BufferOutputStreamEvent {
    /// One ordered, independently owned buffer range.
    Page(BufferOutputPage),
    /// The selected output range was completely read back.
    Complete {
        /// Frame metadata associated with the complete range.
        descriptor: FrameDesc,
        /// Total number of bytes in the selected range.
        total_bytes: u64,
        /// Number of page events emitted.
        page_count: u64,
        /// Number of graph executions represented by the stream.
        graph_submissions: u64,
        /// Number of runtime repeat group submissions used by this graph execution.
        continuation_submissions: u64,
        /// Number of bounded readback range submissions.
        readback_submissions: u64,
    },
    /// A pending stream was cancelled after its active GPU work was retired.
    Cancelled {
        /// Frame metadata associated with the cancelled range.
        descriptor: FrameDesc,
        /// Number of pages emitted before cancellation.
        pages_emitted: u64,
        /// Number of bytes emitted before cancellation.
        bytes_emitted: u64,
    },
}

/// A graph requirement that the texture-only [`GraphSession`] cannot execute yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionCapability {
    /// The selected specialized session mode cannot bind per-frame graph parameters.
    DynamicParameters,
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
    /// The specialized Object Marker pipeline uses phase-owned child sessions not covered by
    /// the generic per-plan estimate API.
    PagedObjectMarker,
    /// The session owns a raw-page out-of-core Object Marker worker instead of the standard executor.
    OutOfCoreObjectMarker,
    /// A graph pass produces more than one output resource.
    MultiOutput,
    /// Legacy capability identifier. Ordered runtime repeat regions are supported by
    /// `GraphSession` and this capability is no longer emitted.
    MultipleRuntimeRepeatRegions,
    /// The selected buffer output cannot be read back by this wgpu session contract.
    BufferReadback,
    /// The session was not created with a reusable selectable-output source plan.
    SelectableOutputs,
    /// The graph input is not a two-dimensional texture.
    InputDimension,
    /// A frame input uses more than one mip level or array layer.
    InputTopology,
    /// The graph output is not a two-dimensional texture.
    OutputDimension,
    /// The graph input format is not supported by this session API. The current wgpu session
    /// accepts packed RGBA8, unsigned RGBA16, RGBA16F, RGBA32F, R16F, and R32F textures.
    InputFormat,
    /// Two named dynamic inputs alias the same logical texture resource.
    AliasedDynamicInputs,
    /// One named dynamic input has more than one graph upload pass.
    MultipleDynamicInputUploads,
    /// The graph output format is not supported by this session API. The current wgpu session
    /// accepts packed RGBA8, unsigned RGBA16, RGBA16F, RGBA32F, R16F, and R32F textures.
    OutputFormat,
}

/// Errors returned by the bounded wgpu processing session.
#[derive(Debug)]
pub enum ProcessingSessionError {
    /// The selected backend could not execute or read back the frame.
    Backend(WgpuBackendError),
    /// The graph contract was invalid.
    Graph(GraphError),
    /// A frame-scoped graph parameter snapshot failed validation.
    GraphParameter(GraphParameterError),
    /// Known packed-payload accounting overflowed while preflighting a plan.
    PayloadEstimate(fluxen_gpu::KnownPayloadEstimateError),
    /// A tensor conversion could not be resolved into an executable boundary.
    TensorConversion(fluxen_gpu::TensorConversionExecutionError),
    /// An effect could not build its graph pass.
    Effect(fluxen_fx::EffectError),
    /// The input byte length did not match the frame descriptor.
    InputLength {
        /// Byte length required by the input descriptor, or `usize::MAX` on size overflow.
        expected: usize,
        /// Number of input bytes supplied by the caller.
        actual: usize,
    },
    /// Named dynamic input payloads do not match the declared binding count or order.
    NamedInputMismatch {
        /// Zero-based position of the first mismatched or missing binding.
        index: usize,
        /// Declared input name at this position, if one exists.
        expected: Option<String>,
        /// Supplied input name at this position, if one exists.
        actual: Option<String>,
    },
    /// The plan's known packed payload exceeds an explicit pre-allocation budget.
    PlanPayloadBudgetExceeded {
        /// Maximum packed plan payload accepted by the caller.
        limit_bytes: u64,
        /// Estimated known payload of the optimized graph plan.
        estimated_bytes: u64,
    },
    /// The per-frame known plan payload multiplied by session capacity exceeds its budget.
    InFlightPlanPayloadBudgetExceeded {
        /// Maximum in-flight plan payload accepted by the caller.
        limit_bytes: u64,
        /// Estimated known payload across the configured in-flight capacity.
        estimated_bytes: u64,
        /// Maximum number of in-flight frames in the session.
        capacity: usize,
    },
    /// Multiplying known per-frame plan payload by the session capacity overflowed `u64`.
    InFlightPlanPayloadOverflow {
        /// Estimated known plan payload for one frame.
        estimated_bytes_per_frame: u64,
        /// Maximum number of in-flight frames in the session.
        capacity: usize,
    },
    /// The bounded queue is full and must be polled before another submission.
    QueueFull {
        /// Maximum number of in-flight submissions configured for the session.
        capacity: usize,
    },
    /// Output selection cannot change while submitted work still occupies the session.
    SessionBusy {
        /// Number of submissions still pending in the session.
        pending: usize,
    },
    /// A runtime algorithm returned a terminal status outside its success/continue contract.
    RuntimeAlgorithmStatus {
        /// Terminal status word returned by the runtime algorithm.
        status: u32,
    },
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
    TemporalConfiguration {
        /// Specific incompatibility with the temporal session contract.
        reason: TemporalConfigurationError,
    },
    /// Temporal GPU orchestration failed.
    Temporal(fluxen_wgpu::TemporalSessionError),
    /// Processed frame metadata or output bytes were invalid.
    Frame(FrameError),
    /// The backend returned bytes that do not match the selected output descriptor.
    OutputLength {
        /// Byte length required by the output descriptor, or `usize::MAX` on size overflow.
        expected: usize,
        /// Number of bytes returned by the backend.
        actual: usize,
    },
    /// A selected buffer range is invalid for its logical descriptor.
    BufferRange(BufferRangeError),
    /// A readback range or page is empty or violates four-byte copy alignment.
    BufferReadbackAlignment {
        /// Requested byte offset within the logical buffer.
        offset: u64,
        /// Requested byte length of the readback range.
        size: u64,
    },
    /// A configured known-payload category exceeds its caller-provided limit.
    KnownPayloadBudgetExceeded {
        /// Category whose reservation exceeds its limit.
        category: KnownPayloadBudgetCategory,
        /// Current or already reserved category bytes.
        current_bytes: u64,
        /// Additional bytes requested by the operation.
        requested_bytes: u64,
        /// Maximum accepted bytes for this category.
        maximum_bytes: u64,
    },
    /// A named graph output binding is invalid for this session.
    OutputBinding(OutputBindingError),
    /// A regional readback request is invalid for the selected graph outputs.
    OutputReadbackRegion(OutputReadbackRegionError),
    /// The preview geometry is invalid for the selected graph texture.
    PreviewGeometry(GraphPreviewGeometryError),
    /// A paged Object Marker stage failed; no intermediate output was published.
    ObjectMarkerPaged(Box<ObjectWatershedPagedSessionError>),
    /// The selected resources do not satisfy the paged Object Marker graph contract.
    ObjectMarkerPagedInvalidContract,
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
            Self::GraphParameter(error) => {
                write!(
                    formatter,
                    "frame-scoped graph parameters are invalid: {error}"
                )
            }
            Self::PayloadEstimate(error) => {
                write!(formatter, "graph payload estimate failed: {error}")
            }
            Self::TensorConversion(error) => {
                write!(formatter, "tensor conversion failed: {error}")
            }
            Self::Effect(error) => write!(formatter, "processing effect failed: {error}"),
            Self::InputLength { expected, actual } => {
                write!(formatter, "input has {actual} bytes, expected {expected}")
            }
            Self::NamedInputMismatch {
                index,
                expected,
                actual,
            } => write!(
                formatter,
                "named input at position {index} is {actual:?}, expected {expected:?}"
            ),
            Self::PlanPayloadBudgetExceeded {
                limit_bytes,
                estimated_bytes,
            } => write!(
                formatter,
                "graph known payload is {estimated_bytes} bytes, exceeding the {limit_bytes}-byte budget"
            ),
            Self::InFlightPlanPayloadBudgetExceeded {
                limit_bytes,
                estimated_bytes,
                capacity,
            } => write!(
                formatter,
                "known plan payload for {capacity} in-flight frames is {estimated_bytes} bytes, exceeding the {limit_bytes}-byte budget"
            ),
            Self::InFlightPlanPayloadOverflow {
                estimated_bytes_per_frame,
                capacity,
            } => write!(
                formatter,
                "known plan payload {estimated_bytes_per_frame} multiplied by capacity {capacity} overflows u64"
            ),
            Self::QueueFull { capacity } => {
                write!(formatter, "processing queue is full ({capacity} frames)")
            }
            Self::SessionBusy { pending } => {
                write!(
                    formatter,
                    "processing session has {pending} pending frame(s)"
                )
            }
            Self::RuntimeAlgorithmStatus { status } => {
                write!(
                    formatter,
                    "runtime algorithm returned terminal status {status}"
                )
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
            Self::KnownPayloadBudgetExceeded {
                category,
                current_bytes,
                requested_bytes,
                maximum_bytes,
            } => write!(
                formatter,
                "known payload category {category:?} needs {current_bytes} + {requested_bytes} bytes, exceeding the {maximum_bytes}-byte budget"
            ),
            Self::OutputBinding(error) => {
                write!(formatter, "graph output binding is invalid: {error}")
            }
            Self::OutputReadbackRegion(error) => {
                write!(
                    formatter,
                    "graph output readback region is invalid: {error}"
                )
            }
            Self::PreviewGeometry(error) => error.fmt(formatter),
            Self::ObjectMarkerPaged(error) => {
                write!(formatter, "paged Object Marker pipeline failed: {error}")
            }
            Self::ObjectMarkerPagedInvalidContract => {
                formatter.write_str("paged Object Marker graph resources are inconsistent")
            }
        }
    }
}

impl Error for ProcessingSessionError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Backend(error) => Some(error),
            Self::Graph(error) => Some(error),
            Self::PayloadEstimate(error) => Some(error),
            Self::TensorConversion(error) => Some(error),
            Self::Effect(error) => Some(error),
            Self::Temporal(error) => Some(error),
            Self::Frame(error) => Some(error),
            Self::BufferRange(error) => Some(error),
            Self::OutputBinding(error) => Some(error),
            Self::ObjectMarkerPaged(error) => Some(error.as_ref()),
            Self::GraphParameter(error) => Some(error),
            Self::OutputReadbackRegion(error) => Some(error),
            Self::PreviewGeometry(error) => Some(error),
            _ => None,
        }
    }
}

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

impl From<GraphParameterError> for ProcessingSessionError {
    fn from(error: GraphParameterError) -> Self {
        Self::GraphParameter(error)
    }
}

impl From<fluxen_gpu::TensorConversionExecutionError> for ProcessingSessionError {
    fn from(error: fluxen_gpu::TensorConversionExecutionError) -> Self {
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

impl From<ObjectWatershedPagedSessionError> for ProcessingSessionError {
    fn from(error: ObjectWatershedPagedSessionError) -> Self {
        Self::ObjectMarkerPaged(Box::new(error))
    }
}

impl From<fluxen_fx::EffectError> for ProcessingSessionError {
    fn from(error: fluxen_fx::EffectError) -> Self {
        Self::Effect(error)
    }
}

impl From<fluxen_wgpu::TemporalSessionError> for ProcessingSessionError {
    fn from(error: fluxen_wgpu::TemporalSessionError) -> Self {
        Self::Temporal(error)
    }
}

/// A graph-owned wgpu runtime session.
///
/// The graph remains declarative after construction. The session owns uploads, bounded
/// in-flight submissions, asynchronous readback, and completion ordering. The graph input must
/// have an upload pass so its payload can be replaced for each submitted frame.
pub struct GraphSession {
    runtime: SessionRuntime,
    compiled_plan: CompiledPlan,
    pending: VecDeque<PendingFrame>,
    pending_output_batches: VecDeque<PendingOutputBatch>,
    input_pool: Vec<Vec<u8>>,
    dynamic_inputs: Vec<(String, fluxen_gpu::TextureId)>,
    capacity: usize,
    temporal: Option<TemporalRuntime>,
    buffer_output: Option<BufferOutputSelection>,
    buffer_output_stream: Option<BufferOutputStream>,
    output_bindings: GraphOutputs,
    output_ranges: Vec<Option<BufferRange>>,
    output_readback_regions: HashMap<String, Roi>,
    host_staged: bool,
    known_payload_budget: Option<KnownPayloadBudget>,
    object_marker_paged: Option<Box<ObjectMarkerPagedPipeline>>,
    selectable_output_source: Option<SelectableOutputSource>,
}

#[allow(
    clippy::large_enum_variant,
    reason = "Keep the executor inline without a heap allocation per local session"
)]
enum SessionRuntime {
    Local(Executor<WgpuBackend>),
    OutOfCore(ObjectMarkerOutOfCoreWorker),
}

impl SessionRuntime {
    fn executor(&self) -> Result<&Executor<WgpuBackend>, ProcessingSessionError> {
        match self {
            Self::Local(executor) => Ok(executor),
            Self::OutOfCore(_) => Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::OutOfCoreObjectMarker,
            }),
        }
    }

    fn executor_mut(&mut self) -> Result<&mut Executor<WgpuBackend>, ProcessingSessionError> {
        match self {
            Self::Local(executor) => Ok(executor),
            Self::OutOfCore(_) => Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::OutOfCoreObjectMarker,
            }),
        }
    }
}

struct SelectableOutputSource {
    plan: fluxen_gpu::RenderPlan,
    input_byte_len: usize,
}

struct TemporalRuntime {
    session: GpuTemporalSession,
    history_texture: fluxen_gpu::TextureId,
}

enum InputExtentPolicy {
    Aligned,
    Independent,
}

impl GraphSession {
    /// Returns the current adapter's diagnostic identity without requesting another device.
    ///
    /// Sessions without an owned local executor return no identity.
    pub fn adapter_identity(&self) -> Option<GraphAdapterIdentity> {
        let info = self.runtime.executor().ok()?.backend().adapter().get_info();
        Some(GraphAdapterIdentity {
            backend: format!("{:?}", info.backend),
            device: info.name,
        })
    }

    #[cfg(test)]
    fn dynamic_upload_capacity(
        plan: &fluxen_gpu::RenderPlan,
        input: fluxen_gpu::TextureId,
    ) -> usize {
        let mut allocations = HashSet::new();
        let steps = plan.steps().filter_map(|step| match step {
            fluxen_gpu::PlanStep::Pass { pass, .. } => Some(pass),
            _ => None,
        });
        plan.passes()
            .iter()
            .chain(steps)
            .filter_map(|pass| match pass {
                Pass::Upload { texture, data }
                    if *texture == input && allocations.insert(data.as_ptr()) =>
                {
                    Some(data.capacity())
                }
                _ => None,
            })
            .sum()
    }

    fn require_standard_executor(&self) -> Result<(), ProcessingSessionError> {
        self.runtime.executor()?;
        Ok(())
    }

    fn require_idle(&self) -> Result<(), ProcessingSessionError> {
        let pending = self.pending_len();
        if pending != 0 {
            return Err(ProcessingSessionError::SessionBusy { pending });
        }
        Ok(())
    }

    fn require_single_input(&self) -> Result<(), ProcessingSessionError> {
        if let Some((index, (name, _))) = self
            .dynamic_inputs
            .iter()
            .enumerate()
            .find(|(_, (_, texture))| *texture != self.compiled_plan.input)
        {
            return Err(ProcessingSessionError::NamedInputMismatch {
                index,
                expected: Some(name.clone()),
                actual: None,
            });
        }
        Ok(())
    }

    fn require_texture_readback(&self) -> Result<(), ProcessingSessionError> {
        self.require_standard_executor()?;
        if !self.output_readback_regions.is_empty() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::SelectableOutputs,
            });
        }
        if self.buffer_output.is_some()
            || !self
                .output_bindings
                .bindings()
                .iter()
                .any(|binding| matches!(binding.resource, OutputResource::Texture(_)))
        {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::BufferReadback,
            });
        }
        Ok(())
    }

    fn require_synchronous_texture(&self) -> Result<(), ProcessingSessionError> {
        self.require_texture_readback()?;
        self.require_idle()?;
        self.require_single_input()
    }

    fn plan_upload_capacity(plan: &fluxen_gpu::RenderPlan) -> Result<u64, ProcessingSessionError> {
        plan.passes().iter().try_fold(0, |total, pass| match pass {
            Pass::Upload { data, .. } | Pass::BufferUpload { data, .. } => {
                Self::checked_payload_add(total, Self::checked_capacity_bytes(data.capacity())?)
            }
            _ => Ok(total),
        })
    }

    fn additional_upload_capacity(&self) -> Result<u64, ProcessingSessionError> {
        let source_bytes = self
            .selectable_output_source
            .as_ref()
            .map(|source| Self::plan_upload_capacity(&source.plan))
            .transpose()?
            .unwrap_or(0);
        self.input_pool
            .iter()
            .try_fold(source_bytes, |total, buffer| {
                Self::checked_payload_add(total, Self::checked_capacity_bytes(buffer.capacity())?)
            })
    }

    fn retained_upload_capacity(&self) -> Result<u64, ProcessingSessionError> {
        Self::checked_payload_add(
            Self::plan_upload_capacity(&self.compiled_plan.plan)?,
            self.additional_upload_capacity()?,
        )
    }

    fn checked_payload_add(total: u64, bytes: u64) -> Result<u64, ProcessingSessionError> {
        total
            .checked_add(bytes)
            .ok_or(ProcessingSessionError::PayloadEstimate(
                fluxen_gpu::KnownPayloadEstimateError::TotalOverflow,
            ))
    }

    fn checked_capacity_bytes(capacity: usize) -> Result<u64, ProcessingSessionError> {
        u64::try_from(capacity).map_err(|_| {
            ProcessingSessionError::PayloadEstimate(
                fluxen_gpu::KnownPayloadEstimateError::TotalOverflow,
            )
        })
    }

    fn checked_budget_capacity(bytes: u64, capacity: usize) -> Result<u64, ProcessingSessionError> {
        let capacity = u64::try_from(capacity).map_err(|_| {
            ProcessingSessionError::PayloadEstimate(
                fluxen_gpu::KnownPayloadEstimateError::TotalOverflow,
            )
        })?;
        bytes
            .checked_mul(capacity)
            .ok_or(ProcessingSessionError::PayloadEstimate(
                fluxen_gpu::KnownPayloadEstimateError::TotalOverflow,
            ))
    }

    fn texture_readback_staging_bytes(
        descriptor: TextureDesc,
    ) -> Result<u64, ProcessingSessionError> {
        const COPY_ALIGNMENT: u64 = 256;
        let bytes_per_texel = u64::try_from(descriptor.format.bytes_per_texel()).map_err(|_| {
            ProcessingSessionError::PayloadEstimate(
                fluxen_gpu::KnownPayloadEstimateError::TextureSizeOverflow,
            )
        })?;
        let row_bytes = u64::from(descriptor.extent.width)
            .checked_mul(bytes_per_texel)
            .ok_or(ProcessingSessionError::PayloadEstimate(
                fluxen_gpu::KnownPayloadEstimateError::TextureSizeOverflow,
            ))?;
        let padded_row_bytes = row_bytes
            .div_ceil(COPY_ALIGNMENT)
            .checked_mul(COPY_ALIGNMENT)
            .ok_or(ProcessingSessionError::PayloadEstimate(
                fluxen_gpu::KnownPayloadEstimateError::TextureSizeOverflow,
            ))?;
        padded_row_bytes
            .checked_mul(u64::from(descriptor.extent.height))
            .and_then(|bytes| bytes.checked_mul(u64::from(descriptor.extent.depth)))
            .ok_or(ProcessingSessionError::PayloadEstimate(
                fluxen_gpu::KnownPayloadEstimateError::TextureSizeOverflow,
            ))
    }

    fn known_output_reservations_per_frame(&self) -> Result<(u64, u64), ProcessingSessionError> {
        Self::output_reservations_per_frame(
            &self.compiled_plan.plan,
            &self.output_bindings,
            &self.output_ranges,
            &self.output_readback_regions,
            self.buffer_output_stream
                .as_ref()
                .map(|stream| stream.page_bytes),
        )
    }

    fn output_reservations_per_frame(
        plan: &fluxen_gpu::RenderPlan,
        output_bindings: &GraphOutputs,
        output_ranges: &[Option<BufferRange>],
        output_readback_regions: &HashMap<String, Roi>,
        stream_page_bytes: Option<u64>,
    ) -> Result<(u64, u64), ProcessingSessionError> {
        if let Some(page_bytes) = stream_page_bytes {
            return Ok((page_bytes.max(4), page_bytes.max(4)));
        }

        let mut staging_bytes = 0_u64;
        let mut host_bytes = 0_u64;
        for (binding, range) in output_bindings.bindings().iter().zip(output_ranges.iter()) {
            let (staging, host) = match binding.resource {
                OutputResource::Texture(texture) => {
                    let descriptor = plan
                        .textures()
                        .iter()
                        .find(|resource| resource.id == texture)
                        .expect("validated output texture")
                        .desc;
                    let region = output_readback_regions.get(&binding.name).copied();
                    let (width, height, depth) = region.map_or(
                        (
                            descriptor.extent.width,
                            descriptor.extent.height,
                            descriptor.extent.depth,
                        ),
                        |region| (region.width, region.height, 1),
                    );
                    let bytes_per_texel = u64::try_from(descriptor.format.bytes_per_texel())
                        .map_err(|_| {
                            ProcessingSessionError::PayloadEstimate(
                                fluxen_gpu::KnownPayloadEstimateError::TextureSizeOverflow,
                            )
                        })?;
                    let host = u64::from(width)
                        .checked_mul(u64::from(height))
                        .and_then(|pixels| pixels.checked_mul(u64::from(depth)))
                        .and_then(|pixels| pixels.checked_mul(bytes_per_texel))
                        .ok_or(ProcessingSessionError::PayloadEstimate(
                            fluxen_gpu::KnownPayloadEstimateError::TextureSizeOverflow,
                        ))?;
                    let mut staging_descriptor = descriptor;
                    staging_descriptor.extent = fluxen_core::Extent::new_3d(width, height, depth);
                    (
                        Self::texture_readback_staging_bytes(staging_descriptor)?,
                        host,
                    )
                }
                OutputResource::Buffer(_) => {
                    let bytes = range.expect("validated buffer output range").size;
                    (bytes, bytes)
                }
                OutputResource::Tensor(_) | OutputResource::External(_) => {
                    return Err(ProcessingSessionError::UnsupportedCapability {
                        capability: SessionCapability::Tensors,
                    });
                }
            };
            staging_bytes = Self::checked_payload_add(staging_bytes, staging)?;
            host_bytes = Self::checked_payload_add(host_bytes, host)?;
        }

        if !plan.runtime_repeat_regions().is_empty() {
            staging_bytes = staging_bytes.max(4);
            host_bytes = host_bytes.max(4);
        }
        Ok((staging_bytes, host_bytes))
    }

    fn known_budget_requirements(&self) -> Result<(u64, u64, u64, u64), ProcessingSessionError> {
        let estimate = self.known_payload_estimate()?;
        let active_gpu = Self::checked_payload_add(
            estimate.in_flight_plan_bytes,
            estimate.temporal_history_bytes,
        )?;
        let (staging_per_frame, host_output_per_frame) =
            self.known_output_reservations_per_frame()?;
        let transfer_staging = Self::checked_budget_capacity(staging_per_frame, self.capacity)?;
        let host_output = Self::checked_budget_capacity(host_output_per_frame, self.capacity)?;
        let host_owned =
            Self::checked_payload_add(estimate.retained_upload_capacity_bytes, host_output)?;
        Ok((
            active_gpu,
            transfer_staging,
            estimate.retained_upload_capacity_bytes,
            host_owned,
        ))
    }

    fn validate_compiled_outputs_budget(
        compiled_plan: &CompiledPlan,
        output_bindings: &GraphOutputs,
        output_ranges: &[Option<BufferRange>],
        capacity: usize,
        stream_page_bytes: Option<u64>,
        additional_upload_bytes: u64,
        budget: KnownPayloadBudget,
    ) -> Result<(), ProcessingSessionError> {
        let pinned_textures = output_bindings
            .bindings()
            .iter()
            .filter_map(|binding| match binding.resource {
                OutputResource::Texture(texture) => Some(texture),
                OutputResource::Buffer(_)
                | OutputResource::Tensor(_)
                | OutputResource::External(_) => None,
            })
            .collect::<Vec<_>>();
        let execution = compiled_plan
            .plan
            .known_execution_payload_estimate(&pinned_textures)
            .map_err(ProcessingSessionError::PayloadEstimate)?;
        let active_per_frame = execution
            .total_bytes
            .checked_sub(execution.history_texture_bytes)
            .ok_or(ProcessingSessionError::PayloadEstimate(
                fluxen_gpu::KnownPayloadEstimateError::TotalOverflow,
            ))?;
        let active_gpu = Self::checked_budget_capacity(active_per_frame, capacity)?;
        let (staging_per_frame, host_output_per_frame) = Self::output_reservations_per_frame(
            &compiled_plan.plan,
            output_bindings,
            output_ranges,
            &HashMap::new(),
            stream_page_bytes,
        )?;
        let transfer_staging = Self::checked_budget_capacity(staging_per_frame, capacity)?;
        let current_upload = Self::checked_payload_add(
            Self::plan_upload_capacity(&compiled_plan.plan)?,
            additional_upload_bytes,
        )?;
        let host_owned = Self::checked_payload_add(
            current_upload,
            Self::checked_budget_capacity(host_output_per_frame, capacity)?,
        )?;
        Self::validate_known_payload_budget(
            budget,
            active_gpu,
            transfer_staging,
            current_upload,
            host_owned,
        )
    }

    fn budget_error(
        category: KnownPayloadBudgetCategory,
        current_bytes: u64,
        requested_bytes: u64,
        maximum_bytes: u64,
    ) -> ProcessingSessionError {
        ProcessingSessionError::KnownPayloadBudgetExceeded {
            category,
            current_bytes,
            requested_bytes,
            maximum_bytes,
        }
    }

    fn validate_known_payload_budget(
        budget: KnownPayloadBudget,
        active_gpu: u64,
        transfer_staging: u64,
        current_upload: u64,
        host_owned: u64,
    ) -> Result<(), ProcessingSessionError> {
        for (category, requested_bytes, maximum_bytes) in [
            (
                KnownPayloadBudgetCategory::ActiveGpu,
                active_gpu,
                budget.max_active_gpu_payload_bytes,
            ),
            (
                KnownPayloadBudgetCategory::TransferStaging,
                transfer_staging,
                budget.max_transfer_staging_bytes,
            ),
            (
                KnownPayloadBudgetCategory::HostOwned,
                host_owned,
                budget.max_host_owned_payload_bytes,
            ),
        ] {
            if requested_bytes > maximum_bytes {
                let (current_bytes, requested_delta) =
                    if category == KnownPayloadBudgetCategory::HostOwned {
                        (
                            current_upload,
                            requested_bytes.checked_sub(current_upload).ok_or(
                                ProcessingSessionError::PayloadEstimate(
                                    fluxen_gpu::KnownPayloadEstimateError::TotalOverflow,
                                ),
                            )?,
                        )
                    } else {
                        (0, requested_bytes)
                    };
                return Err(Self::budget_error(
                    category,
                    current_bytes,
                    requested_delta,
                    maximum_bytes,
                ));
            }
        }
        Ok(())
    }

    fn check_known_payload_budget_for_input(
        &self,
        input_capacity: usize,
        candidate_from_pool: bool,
    ) -> Result<(), ProcessingSessionError> {
        let Some(budget) = self.known_payload_budget else {
            return Ok(());
        };
        let (_, _, current_upload_bytes, host_reservation) = self.known_budget_requirements()?;
        let input_capacity = Self::checked_capacity_bytes(input_capacity)?;
        let projected_upload_bytes = if candidate_from_pool {
            current_upload_bytes
        } else {
            let input_upload_bytes = self
                .compiled_plan
                .plan
                .passes()
                .iter()
                .find_map(|pass| match pass {
                    Pass::Upload { texture, data } if *texture == self.compiled_plan.input => {
                        Some(data.capacity())
                    }
                    Pass::Upload { .. }
                    | Pass::CopyTexture { .. }
                    | Pass::BufferUpload { .. }
                    | Pass::Compute(_)
                    | Pass::MixedCompute(_)
                    | Pass::BufferCompute(_)
                    | Pass::IndirectBufferCompute(_)
                    | Pass::ExternalInference(_) => None,
                })
                .ok_or(GraphError::MissingUpload {
                    texture: self.compiled_plan.input,
                })?;
            let input_upload_bytes = Self::checked_capacity_bytes(input_upload_bytes)?;
            if self.input_pool.len() < self.capacity {
                Self::checked_payload_add(current_upload_bytes, input_capacity)?
            } else {
                current_upload_bytes
                    .checked_sub(input_upload_bytes)
                    .ok_or(ProcessingSessionError::PayloadEstimate(
                        fluxen_gpu::KnownPayloadEstimateError::TotalOverflow,
                    ))?
                    .checked_add(input_capacity)
                    .ok_or(ProcessingSessionError::PayloadEstimate(
                        fluxen_gpu::KnownPayloadEstimateError::TotalOverflow,
                    ))?
            }
        };
        let current_host_bytes = Self::checked_payload_add(
            current_upload_bytes,
            host_reservation.checked_sub(current_upload_bytes).ok_or(
                ProcessingSessionError::PayloadEstimate(
                    fluxen_gpu::KnownPayloadEstimateError::TotalOverflow,
                ),
            )?,
        )?;
        let projected_host_bytes = Self::checked_payload_add(
            projected_upload_bytes,
            host_reservation.checked_sub(current_upload_bytes).ok_or(
                ProcessingSessionError::PayloadEstimate(
                    fluxen_gpu::KnownPayloadEstimateError::TotalOverflow,
                ),
            )?,
        )?;
        if projected_host_bytes > budget.max_host_owned_payload_bytes {
            return Err(Self::budget_error(
                KnownPayloadBudgetCategory::HostOwned,
                current_host_bytes,
                projected_host_bytes.saturating_sub(current_host_bytes),
                budget.max_host_owned_payload_bytes,
            ));
        }
        Ok(())
    }

    fn check_known_payload_budget_for_input_batch(
        &self,
        primary_capacity: usize,
        auxiliary_uploads: &[(fluxen_gpu::TextureId, usize)],
    ) -> Result<(), ProcessingSessionError> {
        let Some(budget) = self.known_payload_budget else {
            return Ok(());
        };
        let (active_gpu, transfer_staging, current_upload, host_owned) =
            self.known_budget_requirements()?;
        let primary_upload_capacity = self
            .compiled_plan
            .plan
            .passes()
            .iter()
            .find_map(|pass| match pass {
                Pass::Upload { texture, data } if *texture == self.compiled_plan.input => {
                    Some(data.capacity())
                }
                _ => None,
            })
            .ok_or(GraphError::MissingUpload {
                texture: self.compiled_plan.input,
            })?;
        let mut replaced_upload_bytes = Self::checked_capacity_bytes(primary_upload_capacity)?;
        let mut staged_upload_bytes = Self::checked_capacity_bytes(primary_capacity)?;
        for (texture, staged_capacity) in auxiliary_uploads {
            let upload_capacity = self
                .compiled_plan
                .plan
                .passes()
                .iter()
                .find_map(|pass| match pass {
                    Pass::Upload {
                        texture: upload_texture,
                        data,
                    } if *upload_texture == *texture => Some(data.capacity()),
                    _ => None,
                })
                .ok_or(GraphError::MissingUpload { texture: *texture })?;
            replaced_upload_bytes = Self::checked_payload_add(
                replaced_upload_bytes,
                Self::checked_capacity_bytes(upload_capacity)?,
            )?;
            staged_upload_bytes = Self::checked_payload_add(
                staged_upload_bytes,
                Self::checked_capacity_bytes(*staged_capacity)?,
            )?;
        }
        let available_pool_slots = self.capacity.saturating_sub(self.input_pool.len());
        let mut recyclable_old_bytes = 0_u64;
        if available_pool_slots > 0 {
            recyclable_old_bytes = Self::checked_payload_add(
                recyclable_old_bytes,
                Self::checked_capacity_bytes(primary_upload_capacity)?,
            )?;
        }
        for (texture, _) in auxiliary_uploads
            .iter()
            .take(available_pool_slots.saturating_sub(1))
        {
            let old_capacity = self
                .compiled_plan
                .plan
                .passes()
                .iter()
                .find_map(|pass| match pass {
                    Pass::Upload {
                        texture: upload_texture,
                        data,
                    } if upload_texture == texture => Some(data.capacity()),
                    _ => None,
                })
                .ok_or(GraphError::MissingUpload { texture: *texture })?;
            recyclable_old_bytes = Self::checked_payload_add(
                recyclable_old_bytes,
                Self::checked_capacity_bytes(old_capacity)?,
            )?;
        }
        let projected_upload = current_upload
            .checked_sub(replaced_upload_bytes)
            .and_then(|bytes| bytes.checked_add(staged_upload_bytes))
            .and_then(|bytes| bytes.checked_add(recyclable_old_bytes))
            .ok_or(ProcessingSessionError::PayloadEstimate(
                fluxen_gpu::KnownPayloadEstimateError::TotalOverflow,
            ))?;
        let output_reservations = host_owned.checked_sub(current_upload).ok_or(
            ProcessingSessionError::PayloadEstimate(
                fluxen_gpu::KnownPayloadEstimateError::TotalOverflow,
            ),
        )?;
        let projected_host_owned =
            Self::checked_payload_add(projected_upload, output_reservations)?;
        Self::validate_known_payload_budget(
            budget,
            active_gpu,
            transfer_staging,
            current_upload,
            projected_host_owned,
        )
    }

    fn known_pending_readback_staging_bytes(&self) -> Result<u64, ProcessingSessionError> {
        let temporal_bytes = self.pending.iter().try_fold(0_u64, |total, frame| {
            Self::checked_payload_add(total, frame.readback.staging_buffer_size_bytes())
        })?;
        self.pending_output_batches
            .iter()
            .flat_map(|batch| batch.readbacks.iter())
            .try_fold(temporal_bytes, |total, readback| {
                let ticket = match readback {
                    PendingOutputReadback::Texture { ticket, .. }
                    | PendingOutputReadback::Buffer { ticket, .. }
                    | PendingOutputReadback::RuntimeStatus { ticket } => ticket,
                };
                let bytes = match ticket {
                    OutputReadbackTicket::Texture(ticket) => ticket.staging_buffer_size_bytes(),
                    OutputReadbackTicket::TextureRegion(ticket) => {
                        ticket.staging_buffer_size_bytes()
                    }
                    OutputReadbackTicket::Buffer(ticket) => ticket.staging_buffer_size_bytes(),
                };
                Self::checked_payload_add(total, bytes)
            })
    }

    fn known_retained_host_output_capacity_bytes(&self) -> Result<u64, ProcessingSessionError> {
        let temporal_bytes = self.pending.iter().try_fold(0_u64, |total, frame| {
            let bytes = frame
                .pixels
                .as_ref()
                .map(|pixels| pixels.capacity())
                .unwrap_or_default();
            Self::checked_payload_add(total, Self::checked_capacity_bytes(bytes)?)
        })?;
        let batch_bytes =
            self.pending_output_batches
                .iter()
                .try_fold(temporal_bytes, |total, batch| {
                    batch.values.iter().try_fold(total, |total, value| {
                        let bytes = match value {
                            Some(GraphOutputValue::Texture { pixels, .. }) => pixels.capacity(),
                            Some(GraphOutputValue::TextureRegion { pixels, .. }) => {
                                pixels.capacity()
                            }
                            Some(GraphOutputValue::Buffer(readback)) => readback.capacity_bytes(),
                            None => 0,
                        };
                        Self::checked_payload_add(total, Self::checked_capacity_bytes(bytes)?)
                    })
                })?;
        self.buffer_output_stream
            .iter()
            .flat_map(|stream| &stream.terminal_events)
            .try_fold(batch_bytes, |total, event| {
                let bytes = match event {
                    BufferOutputStreamEvent::Page(page) => page.bytes.capacity(),
                    BufferOutputStreamEvent::Complete { .. }
                    | BufferOutputStreamEvent::Cancelled { .. } => 0,
                };
                Self::checked_payload_add(total, Self::checked_capacity_bytes(bytes)?)
            })
    }

    fn compile_with_plan_payload_budget(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: fluxen_gpu::TextureId,
        limit_bytes: u64,
    ) -> Result<(CompiledPlan, GraphSessionOutput), ProcessingSessionError> {
        let (compiled, selected) = Self::compile_plan(graph, input, output, false)?;
        let estimate = compiled
            .plan
            .known_execution_payload_estimate(&[output])
            .map_err(ProcessingSessionError::PayloadEstimate)?;
        if estimate.total_bytes > limit_bytes {
            return Err(ProcessingSessionError::PlanPayloadBudgetExceeded {
                limit_bytes,
                estimated_bytes: estimate.total_bytes,
            });
        }
        Ok((compiled, selected))
    }

    fn compile_with_in_flight_plan_payload_budget(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: fluxen_gpu::TextureId,
        capacity: usize,
        limit_bytes: u64,
    ) -> Result<(CompiledPlan, GraphSessionOutput), ProcessingSessionError> {
        if capacity == 0 {
            return Err(ProcessingSessionError::QueueFull { capacity });
        }
        let (compiled, selected) = Self::compile_plan(graph, input, output, false)?;
        let estimate = compiled
            .plan
            .known_execution_payload_estimate(&[output])
            .map_err(ProcessingSessionError::PayloadEstimate)?;
        let per_frame_bytes = estimate
            .total_bytes
            .checked_sub(estimate.history_texture_bytes)
            .ok_or(ProcessingSessionError::PayloadEstimate(
                fluxen_gpu::KnownPayloadEstimateError::TotalOverflow,
            ))?;
        let multiplier = u64::try_from(capacity).map_err(|_| {
            ProcessingSessionError::InFlightPlanPayloadOverflow {
                estimated_bytes_per_frame: per_frame_bytes,
                capacity,
            }
        })?;
        let estimated_bytes = per_frame_bytes.checked_mul(multiplier).ok_or(
            ProcessingSessionError::InFlightPlanPayloadOverflow {
                estimated_bytes_per_frame: per_frame_bytes,
                capacity,
            },
        )?;
        let estimated_bytes = estimated_bytes
            .checked_add(estimate.history_texture_bytes)
            .ok_or(ProcessingSessionError::InFlightPlanPayloadOverflow {
                estimated_bytes_per_frame: per_frame_bytes,
                capacity,
            })?;
        if estimated_bytes > limit_bytes {
            return Err(ProcessingSessionError::InFlightPlanPayloadBudgetExceeded {
                limit_bytes,
                estimated_bytes,
                capacity,
            });
        }
        Ok((compiled, selected))
    }

    fn compile_plan(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: fluxen_gpu::TextureId,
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
                fluxen_gpu::Pass::Upload { texture, .. } if *texture == input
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
        input: fluxen_gpu::TextureId,
        outputs: &GraphOutputs,
    ) -> Result<(CompiledPlan, Vec<Option<BufferRange>>), ProcessingSessionError> {
        let (compiled, ranges, _) =
            Self::compile_outputs_plan_with_full_estimate(graph, input, outputs)?;
        Ok((compiled, ranges))
    }

    fn compile_outputs_plan_with_full_estimate(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        outputs: &GraphOutputs,
    ) -> Result<(CompiledPlan, Vec<Option<BufferRange>>, u64), ProcessingSessionError> {
        if outputs.bindings().is_empty() {
            return Err(GraphError::EmptyOutputSelection.into());
        }
        let full_plan = graph.finish()?;
        Self::compile_outputs_plan_from_full(full_plan, input, outputs)
    }

    fn compile_outputs_plan_from_full(
        full_plan: fluxen_gpu::RenderPlan,
        input: fluxen_gpu::TextureId,
        outputs: &GraphOutputs,
    ) -> Result<(CompiledPlan, Vec<Option<BufferRange>>, u64), ProcessingSessionError> {
        let full_payload = full_plan
            .known_execution_payload_estimate(&[])
            .map_err(ProcessingSessionError::PayloadEstimate)?
            .total_bytes;
        full_plan.validate_output_bindings(outputs.bindings())?;
        let resources = outputs
            .bindings()
            .iter()
            .map(|binding| binding.resource.clone())
            .collect::<Vec<_>>();
        let (mut plan, _) = full_plan.optimize_for_outputs(&resources)?;
        Self::preflight_outputs_plan(&plan, input, outputs)?;
        if !plan.passes().iter().any(|pass| {
            matches!(
                pass,
                fluxen_gpu::Pass::Upload { texture, .. } if *texture == input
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
            full_payload,
        ))
    }

    fn preflight_outputs_plan(
        plan: &fluxen_gpu::RenderPlan,
        input: fluxen_gpu::TextureId,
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
                    Self::validate_buffer_readback(descriptor, binding.buffer_range)?;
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
        plan: &fluxen_gpu::RenderPlan,
        input: fluxen_gpu::TextureId,
        output: fluxen_gpu::TextureId,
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
            .any(|pass| matches!(pass, fluxen_gpu::Pass::ExternalInference(_)))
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
                fluxen_gpu::Pass::BufferUpload { .. }
                    | fluxen_gpu::Pass::BufferCompute(_)
                    | fluxen_gpu::Pass::IndirectBufferCompute(_)
            ) || matches!(
                pass,
                fluxen_gpu::Pass::MixedCompute(compute)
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
            fluxen_gpu::Pass::Compute(compute) => compute.writes.len() > 1,
            fluxen_gpu::Pass::MixedCompute(compute) => compute.writes.len() > 1,
            fluxen_gpu::Pass::Upload { .. }
            | fluxen_gpu::Pass::CopyTexture { .. }
            | fluxen_gpu::Pass::BufferUpload { .. }
            | fluxen_gpu::Pass::BufferCompute(_)
            | fluxen_gpu::Pass::IndirectBufferCompute(_)
            | fluxen_gpu::Pass::ExternalInference(_) => false,
        }) {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::MultiOutput,
            });
        }
        Ok(())
    }

    fn validate_readback_alignment(range: BufferRange) -> Result<(), ProcessingSessionError> {
        if range.size == 0 || !range.offset.is_multiple_of(4) || !range.size.is_multiple_of(4) {
            return Err(ProcessingSessionError::BufferReadbackAlignment {
                offset: range.offset,
                size: range.size,
            });
        }
        Ok(())
    }

    fn validate_buffer_readback(
        descriptor: BufferDesc,
        range: Option<BufferRange>,
    ) -> Result<(), ProcessingSessionError> {
        if !descriptor.usage.contains(BufferUsage::COPY_SRC)
            || descriptor.size == 0
            || !descriptor.size.is_multiple_of(4)
        {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::BufferReadback,
            });
        }
        if let Some(range) = range {
            range.validate(descriptor)?;
            Self::validate_readback_alignment(range)?;
        }
        Ok(())
    }

    fn preflight_buffer_plan(
        plan: &fluxen_gpu::RenderPlan,
        input: fluxen_gpu::TextureId,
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
        Self::validate_buffer_readback(output_resource.desc, Some(range))?;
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
        input: fluxen_gpu::TextureId,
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
        input: fluxen_gpu::TextureId,
        output: fluxen_gpu::TextureId,
    ) -> Result<(CompiledPlan, GraphSessionOutput), ProcessingSessionError> {
        let mut plan = graph.finish()?;
        Self::preflight_host_staged_plan(&plan, input, output)?;
        if !plan.passes().iter().any(|pass| {
            matches!(
                pass,
                fluxen_gpu::Pass::Upload { texture, .. } if *texture == input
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
        plan: &fluxen_gpu::RenderPlan,
        input: fluxen_gpu::TextureId,
        output: fluxen_gpu::TextureId,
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
        if input_desc.format != fluxen_core::PixelFormat::Rgba32Float {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::InputFormat,
            });
        }
        if output_desc.format != fluxen_core::PixelFormat::Rgba32Float {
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
            | Pass::CopyTexture { .. }
            | Pass::BufferUpload { .. }
            | Pass::BufferCompute(_)
            | Pass::IndirectBufferCompute(_)
            | Pass::ExternalInference(_) => false,
        }) {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::MultiOutput,
            });
        }
        for conversion in plan.tensor_conversions() {
            let execution = plan.tensor_conversion_execution(conversion)?;
            if execution.texture_desc.format != fluxen_core::PixelFormat::Rgba32Float
                || execution.tensor_desc.layout != fluxen_core::TensorLayout::NHWC
                || execution.tensor_desc.memory != fluxen_gpu::TensorMemory::Host
            {
                return Err(ProcessingSessionError::UnsupportedCapability {
                    capability: SessionCapability::TensorConversions,
                });
            }
        }
        if !plan.tensor_conversions().iter().any(|conversion| {
            conversion.kind == fluxen_gpu::TensorConversionKind::ImageToTensor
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
        plan: &fluxen_gpu::RenderPlan,
        input: fluxen_gpu::TextureId,
        output: fluxen_gpu::TextureId,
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
        if !history.has_same_layout(input_desc) || !history.has_same_layout(output_desc) {
            return Err(ProcessingSessionError::TemporalConfiguration {
                reason: TemporalConfigurationError::HistoryDescriptorMismatch,
            });
        }
        Ok(())
    }

    fn single_texture_output(output: fluxen_gpu::TextureId) -> GraphOutputs {
        GraphOutputs::try_new(vec![OutputBinding::new(
            "output",
            OutputResource::Texture(output),
        )])
        .expect("single output binding has a valid name")
    }

    /// Validates the selected texture using the graph checks of [`Self::new`].
    ///
    /// Declare the input upload explicitly. Session capability checks apply after
    /// pruning unrelated passes. This does not check queue capacity, create a backend
    /// or guarantee device support. For a plan budget use [`Self::preflight_with_plan_payload_budget`].
    pub fn preflight(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: fluxen_gpu::TextureId,
    ) -> Result<GraphSessionOutput, ProcessingSessionError> {
        graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        let outputs = Self::single_texture_output(output);
        let (compiled, _) = Self::compile_outputs_plan(graph, input, &outputs)
            .map_err(map_legacy_output_binding_error)?;
        Ok(GraphSessionOutput {
            texture: compiled.output,
            descriptor: compiled.output_desc,
        })
    }

    /// Validates that a graph's known packed allocation payload fits an explicit byte budget.
    ///
    /// The estimate is based on logical texture slots and declared storage buffers. It excludes
    /// staging/readback allocations, host input/output retention, allocator overhead, and opaque
    /// driver residency; use this as a deterministic plan preflight, not a physical-memory claim.
    pub fn preflight_with_plan_payload_budget(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: fluxen_gpu::TextureId,
        limit_bytes: u64,
    ) -> Result<GraphSessionOutput, ProcessingSessionError> {
        let (_, selected) =
            Self::compile_with_plan_payload_budget(graph, input, output, limit_bytes)?;
        Ok(selected)
    }

    /// Validates the known GPU plan payload multiplied by the session's in-flight capacity.
    ///
    /// This deterministic estimate covers the optimized plan's texture slots, individually
    /// allocated textures, and graph buffers once per in-flight frame. It excludes host vectors,
    /// upload/readback staging, uniform buffers, idle pools, temporal history, and opaque driver
    /// residency; it is not a complete session or physical-memory cap.
    pub fn preflight_with_in_flight_plan_payload_budget(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: fluxen_gpu::TextureId,
        capacity: usize,
        limit_bytes: u64,
    ) -> Result<GraphSessionOutput, ProcessingSessionError> {
        let (_, selected) = Self::compile_with_in_flight_plan_payload_budget(
            graph,
            input,
            output,
            capacity,
            limit_bytes,
        )?;
        Ok(selected)
    }

    /// Validates the bounded RGBA32F host-staged external graph contract without creating a GPU
    /// backend. The graph must contain image/tensor conversions and one external pass; provider
    /// execution remains supplied by [`Self::process_host_staged`].
    pub fn preflight_host_staged(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: fluxen_gpu::TextureId,
    ) -> Result<GraphSessionOutput, ProcessingSessionError> {
        let (_, selected) = Self::compile_host_staged_plan(graph, input, output)?;
        Ok(selected)
    }

    /// Validates the one-history, one-in-flight temporal graph contract.
    pub fn preflight_temporal(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: fluxen_gpu::TextureId,
        capacity: usize,
        requirements: TemporalRequirements,
    ) -> Result<GraphSessionOutput, ProcessingSessionError> {
        Self::validate_temporal_options(capacity, requirements)?;
        let (_, selected) = Self::compile_plan(graph, input, output, true)?;
        Ok(selected)
    }

    /// Validates selected graph outputs against known payload limits without creating a backend.
    pub fn preflight_outputs_with_known_payload_budget(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        outputs: GraphOutputs,
        capacity: usize,
        budget: KnownPayloadBudget,
    ) -> Result<(), ProcessingSessionError> {
        if capacity == 0 {
            return Err(ProcessingSessionError::QueueFull { capacity });
        }
        let (compiled_plan, output_ranges) = Self::compile_outputs_plan(graph, input, &outputs)?;
        Self::validate_compiled_outputs_budget(
            &compiled_plan,
            &outputs,
            &output_ranges,
            capacity,
            None,
            0,
            budget,
        )
    }

    /// Validates a graph that reads a texture input and returns a storage-buffer result.
    ///
    /// The buffer needs `COPY_SRC` and a size divisible by four. For a supported buffer,
    /// overflow and bounds errors return [`ProcessingSessionError::BufferRange`] before
    /// checking for an empty or misaligned range ([`ProcessingSessionError::BufferReadbackAlignment`]).
    /// The graph must remain GPU-only apart from that final readback.
    pub fn preflight_buffer_output(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: BufferId,
        range: BufferRange,
    ) -> Result<BufferRange, ProcessingSessionError> {
        let (_, selection) = Self::compile_buffer_plan(graph, input, output, range)?;
        Ok(selection.range)
    }

    pub(crate) fn preflight_buffer_output_with_backend(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: BufferId,
        range: BufferRange,
        backend: &WgpuBackend,
    ) -> Result<(), ProcessingSessionError> {
        let (compiled, _) = Self::compile_buffer_plan(graph, input, output, range)?;
        backend.preflight_plan_capabilities(&compiled.plan)?;
        Ok(())
    }

    /// Creates a bounded session for an ordered set of texture and storage-buffer outputs.
    ///
    /// Each call to [`Self::submit_outputs`] starts one graph execution. Plans with a runtime repeat
    /// region may submit additional GPU chunks while polling. Readbacks are returned in output order.
    pub fn new_outputs(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        outputs: GraphOutputs,
        capacity: usize,
    ) -> Result<Self, ProcessingSessionError> {
        Self::new_outputs_internal(graph, input, outputs, capacity, None, None, None)
    }

    /// Creates a bounded image session whose texture output can be changed after submitted work
    /// has retired.
    ///
    /// The graph is compiled once as a reusable source. Each selection derives a dependency-pruned
    /// plan while preserving the graph's resource identities and the session's executor. Only
    /// standard, non-temporal 2D texture outputs are supported. Call [`Self::select_outputs`]
    /// after [`Self::pending_len`] reaches zero; a pending selection returns
    /// [`ProcessingSessionError::SessionBusy`].
    ///
    /// Unlike [`Self::new_outputs`], this constructor retains a complete source plan so it can
    /// rebuild output variants. Dynamic input upload bytes are removed from that retained source;
    /// the active plan and its bounded reusable input pool own frame-sized upload storage. Static
    /// upload payloads remain in both plans and are cloned temporarily while building a variant.
    /// Adding a missing upload requires [`TextureUsage::COPY_DST`]. If the frame-sized
    /// upload reservation fails, the session reports [`GraphError::UploadTooLarge`].
    pub fn new_with_selectable_outputs(
        mut graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        outputs: GraphOutputs,
        capacity: usize,
    ) -> Result<Self, ProcessingSessionError> {
        if capacity == 0 {
            return Err(ProcessingSessionError::QueueFull { capacity });
        }
        if outputs
            .bindings()
            .iter()
            .any(|binding| !matches!(binding.resource, OutputResource::Texture(_)))
        {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::Buffers,
            });
        }
        let input_desc = graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        let input_byte_len = input_desc
            .byte_size()
            .ok_or(GraphError::UploadTooLarge { texture: input })?;
        let upload_count = graph.upload_count(input);
        if upload_count > 1 {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::MultipleDynamicInputUploads,
            });
        }
        if upload_count == 0 {
            Self::add_frame_upload(&mut graph, input, input_desc.usage, input_byte_len)?;
        }
        let mut source = graph.finish()?;
        let input_payload = source.take_upload(input)?;
        if input_payload.len() != input_byte_len {
            return Err(GraphError::UploadLength {
                texture: input,
                expected: input_byte_len,
                actual: input_payload.len(),
            }
            .into());
        }
        let mut initial_source = source.clone();
        initial_source.replace_upload(input, Self::zeroed_upload(input, input_byte_len)?)?;
        let (mut compiled_plan, output_ranges, _) =
            Self::compile_outputs_plan_from_full(initial_source, input, &outputs)?;
        compiled_plan.plan.replace_upload(input, input_payload)?;
        let backend = WgpuBackend::new()?.with_max_in_flight(capacity)?;
        backend.preflight_plan_capabilities(&compiled_plan.plan)?;
        let session = Self {
            runtime: SessionRuntime::Local(Executor::new(backend)),
            compiled_plan,
            pending: VecDeque::new(),
            pending_output_batches: VecDeque::new(),
            input_pool: Vec::new(),
            dynamic_inputs: Vec::new(),
            capacity,
            temporal: None,
            buffer_output: None,
            buffer_output_stream: None,
            output_bindings: outputs,
            output_ranges,
            output_readback_regions: HashMap::new(),
            host_staged: false,
            known_payload_budget: None,
            object_marker_paged: None,
            selectable_output_source: Some(SelectableOutputSource {
                plan: source,
                input_byte_len,
            }),
        };
        Ok(session)
    }

    /// Changes the selected texture outputs after all submitted work has retired.
    ///
    /// Validation and plan compilation complete before the active plan or output binding changes.
    /// The graph's resource IDs and the current executor are preserved. This operation is
    /// available only on sessions created by [`Self::new_with_selectable_outputs`].
    pub fn select_outputs(&mut self, outputs: GraphOutputs) -> Result<(), ProcessingSessionError> {
        if self.pending_len() != 0 {
            return Err(ProcessingSessionError::SessionBusy {
                pending: self.pending_len(),
            });
        }
        let source = self.selectable_output_source.as_ref().ok_or(
            ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::SelectableOutputs,
            },
        )?;
        if outputs
            .bindings()
            .iter()
            .any(|binding| !matches!(binding.resource, OutputResource::Texture(_)))
        {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::Buffers,
            });
        }
        let input = self.compiled_plan.input;
        let mut candidate_source = source.plan.clone();
        candidate_source
            .replace_upload(input, Self::zeroed_upload(input, source.input_byte_len)?)?;
        let (candidate, ranges, _) = Self::compile_outputs_plan_from_full(
            candidate_source,
            self.compiled_plan.input,
            &outputs,
        )?;
        if let Some(budget) = self.known_payload_budget {
            Self::validate_compiled_outputs_budget(
                &candidate,
                &outputs,
                &ranges,
                self.capacity,
                None,
                self.additional_upload_capacity()?,
                budget,
            )?;
        }
        self.runtime
            .executor()?
            .backend()
            .preflight_plan_capabilities(&candidate.plan)?;
        self.compiled_plan = candidate;
        self.output_bindings = outputs;
        self.output_ranges = ranges;
        self.output_readback_regions.clear();
        Ok(())
    }

    /// Configures exact regional readback for selected texture outputs.
    ///
    /// The graph still computes every selected texture in full. A configured region changes
    /// only the GPU texture-to-buffer copy and returned host payload. Regions use top-left-origin
    /// source pixel coordinates, must be non-empty and fully inside the source extent, and are
    /// returned as tightly packed bytes with the original texture descriptor and explicit region
    /// metadata. Outputs omitted from `regions` retain full-frame readback. The update is atomic
    /// and cannot be made while submissions are pending.
    pub fn set_output_readback_regions(
        &mut self,
        regions: &[OutputReadbackRegion],
    ) -> Result<(), ProcessingSessionError> {
        let pending = self.pending_len();
        if pending != 0 {
            return Err(ProcessingSessionError::SessionBusy { pending });
        }
        self.runtime.executor()?;
        if self.temporal.is_some() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::TemporalHistory,
            });
        }

        let mut candidate = HashMap::with_capacity(regions.len());
        for request in regions {
            if candidate.contains_key(&request.output) {
                return Err(ProcessingSessionError::OutputReadbackRegion(
                    OutputReadbackRegionError::DuplicateOutput {
                        output: request.output.clone(),
                    },
                ));
            }
            let binding = self
                .output_bindings
                .bindings()
                .iter()
                .find(|binding| binding.name == request.output)
                .ok_or_else(|| {
                    ProcessingSessionError::OutputReadbackRegion(
                        OutputReadbackRegionError::UnknownOutput {
                            output: request.output.clone(),
                        },
                    )
                })?;
            let OutputResource::Texture(texture) = binding.resource else {
                return Err(ProcessingSessionError::OutputReadbackRegion(
                    OutputReadbackRegionError::NonTextureOutput {
                        output: request.output.clone(),
                    },
                ));
            };
            let descriptor = self
                .compiled_plan
                .plan
                .textures()
                .iter()
                .find(|resource| resource.id == texture)
                .ok_or(GraphError::UnknownTexture { texture })?
                .desc;
            let Some((end_x, end_y)) = request
                .region
                .end()
                .ok()
                .filter(|_| request.region.width != 0 && request.region.height != 0)
            else {
                return Err(ProcessingSessionError::OutputReadbackRegion(
                    OutputReadbackRegionError::InvalidRegion {
                        output: request.output.clone(),
                    },
                ));
            };
            if end_x > descriptor.extent.width || end_y > descriptor.extent.height {
                return Err(ProcessingSessionError::OutputReadbackRegion(
                    OutputReadbackRegionError::OutOfBounds {
                        output: request.output.clone(),
                        region: request.region,
                        extent: descriptor.extent,
                    },
                ));
            }
            candidate.insert(request.output.clone(), request.region);
        }

        let previous = std::mem::replace(&mut self.output_readback_regions, candidate);
        if let Some(budget) = self.known_payload_budget {
            let checked = self.known_budget_requirements().and_then(
                |(active_gpu, staging, upload, host_owned)| {
                    Self::validate_known_payload_budget(
                        budget, active_gpu, staging, upload, host_owned,
                    )
                },
            );
            if let Err(error) = checked {
                self.output_readback_regions = previous;
                return Err(error);
            }
        }
        Ok(())
    }

    /// Creates a bounded named-input session with one selected texture output named `preview`.
    ///
    /// The graph supplies the complete, scaled, or cropped texture. This constructor validates the
    /// preview geometry before backend initialization and translates any regional readback to the
    /// selected texture's local pixel coordinates. Graph work is limited to the selected output,
    /// and unrelated texture and buffer allocations are discarded. A regional output reports that
    /// local rectangle.
    /// Keep the request's geometry to map it back to original image coordinates. Input submissions
    /// and frame metadata follow [`Self::new_with_inputs`].
    pub fn new_for_preview(
        graph: RenderGraph,
        inputs: GraphInputs,
        primary_input: &str,
        request: GraphPreviewRequest,
        capacity: usize,
    ) -> Result<Self, ProcessingSessionError> {
        let extent = graph
            .texture_desc(request.texture)
            .ok_or(GraphError::UnknownTexture {
                texture: request.texture,
            })?
            .extent;
        let readback = request
            .validate_readback(extent)
            .map_err(ProcessingSessionError::PreviewGeometry)?;
        let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
            "preview",
            OutputResource::Texture(request.texture),
        )])
        .expect("the fixed preview output binding is valid");
        let mut session = Self::new_with_inputs(graph, inputs, primary_input, outputs, capacity)?;
        let mut retained = session
            .dynamic_inputs
            .iter()
            .map(|(_, texture)| AllocationResource::Texture(*texture))
            .collect::<Vec<_>>();
        retained.push(AllocationResource::Texture(request.texture));
        session
            .compiled_plan
            .plan
            .discard_unused_allocations(&retained);
        if let Some(region) = readback {
            session.set_output_readback_regions(&[OutputReadbackRegion::new("preview", region)])?;
        }
        Ok(session)
    }

    fn zeroed_upload(
        texture: fluxen_gpu::TextureId,
        byte_len: usize,
    ) -> Result<Vec<u8>, GraphError> {
        let mut pixels = Vec::new();
        pixels
            .try_reserve_exact(byte_len)
            .map_err(|_| GraphError::UploadTooLarge { texture })?;
        pixels.resize(byte_len, 0);
        Ok(pixels)
    }

    fn add_frame_upload(
        graph: &mut RenderGraph,
        texture: fluxen_gpu::TextureId,
        usage: TextureUsage,
        byte_len: usize,
    ) -> Result<(), GraphError> {
        if !usage.contains(TextureUsage::COPY_DST) {
            return Err(GraphError::MissingTextureUsage {
                texture,
                required: TextureUsage::COPY_DST,
            });
        }
        graph.add_upload(texture, Self::zeroed_upload(texture, byte_len)?)?;
        Ok(())
    }

    fn prepare_frame_input(
        graph: &mut RenderGraph,
        texture: fluxen_gpu::TextureId,
    ) -> Result<TextureDesc, ProcessingSessionError> {
        let upload_count = graph.upload_count(texture);
        if upload_count > 1 {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::MultipleDynamicInputUploads,
            });
        }
        let descriptor = graph
            .texture_desc(texture)
            .ok_or(GraphError::UnknownTexture { texture })?;
        if descriptor.dimension != ResourceDimension::D2 || descriptor.extent.depth != 1 {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::InputDimension,
            });
        }
        if descriptor.mip_levels != 1 || descriptor.array_layers != 1 {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::InputTopology,
            });
        }
        if !supports_graph_session_format(descriptor.format) {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::InputFormat,
            });
        }
        let byte_len = descriptor
            .byte_size()
            .ok_or(ProcessingSessionError::InputLength {
                expected: usize::MAX,
                actual: 0,
            })?;
        if upload_count == 0 {
            Self::add_frame_upload(graph, texture, descriptor.usage, byte_len)?;
        }
        Ok(descriptor)
    }

    /// Creates a bounded session for an ordered set of dynamic texture inputs.
    ///
    /// Each submission supplies one synchronized pixel payload per binding in `inputs`; the
    /// `primary_input` binding supplies frame metadata and its descriptor must match
    /// [`FrameDesc::image`]. Inputs must be single-mip, single-layer 2D textures. Payloads are
    /// validated against their declared descriptors. Inputs normally share the primary extent.
    /// Blend color inputs may start at different sizes when explicit affine warps bring them
    /// to matching extents at each Blend. Any color source in the stack can be primary.
    /// A matte may have its own extent and may itself be a Blend. A source used only
    /// as a matte cannot establish the primary color path. Both color and matte paths can use
    /// extent-preserving unary compute passes and explicit affine warps. The session never
    /// resizes an upload. Scalar `R16Float` and `R32Float` inputs
    /// may be mixed in one batch. Buffer and tensor inputs are not accepted by this frame-oriented
    /// session API. For custom passes that map each source independently, use
    /// [`Self::new_with_independent_inputs`].
    ///
    /// # Errors
    ///
    /// Returns an error for incompatible bindings, formats or extents, a missing primary,
    /// zero capacity, an invalid graph or a backend initialization failure.
    pub fn new_with_inputs(
        graph: RenderGraph,
        inputs: GraphInputs,
        primary_input: &str,
        outputs: GraphOutputs,
        capacity: usize,
    ) -> Result<Self, ProcessingSessionError> {
        Self::with_input_extents(
            graph,
            inputs,
            primary_input,
            outputs,
            capacity,
            InputExtentPolicy::Aligned,
        )
    }

    /// Creates a bounded wgpu session whose named textures may have independent sizes.
    ///
    /// Use this when each pass maps its own input coordinates and handles bounds. The
    /// session uploads each texture at its declared size without resizing or padding it
    /// to the primary extent. Each graph operation still requires compatible resources.
    ///
    /// As in [`Self::new_with_inputs`], supply one synchronized payload per binding in
    /// order to [`Self::submit_inputs`]. The primary texture must match [`FrameDesc::image`].
    /// The other textures keep their own byte lengths. Dynamic textures must share a
    /// format or use only `R16Float` and `R32Float`. Capacity counts in-flight frames.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use fluxen::graph::{GraphInputs, GraphOutputs, GraphSession, ProcessingSessionError, RenderGraph};
    ///
    /// fn scene(graph: RenderGraph, inputs: GraphInputs, outputs: GraphOutputs)
    ///     -> Result<GraphSession, ProcessingSessionError>
    /// {
    ///     GraphSession::new_with_independent_inputs(graph, inputs, "background", outputs, 2)
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error for missing or aliased bindings, incompatible texture formats
    /// or layouts, zero capacity, an invalid graph or a backend initialization failure.
    pub fn new_with_independent_inputs(
        graph: RenderGraph,
        inputs: GraphInputs,
        primary_input: &str,
        outputs: GraphOutputs,
        capacity: usize,
    ) -> Result<Self, ProcessingSessionError> {
        Self::with_input_extents(
            graph,
            inputs,
            primary_input,
            outputs,
            capacity,
            InputExtentPolicy::Independent,
        )
    }

    fn with_input_extents(
        mut graph: RenderGraph,
        inputs: GraphInputs,
        primary_input: &str,
        outputs: GraphOutputs,
        capacity: usize,
        extent_policy: InputExtentPolicy,
    ) -> Result<Self, ProcessingSessionError> {
        let mut dynamic_inputs = Vec::with_capacity(inputs.bindings().len());
        let mut input_descriptors = Vec::with_capacity(inputs.bindings().len());
        let mut dynamic_textures = HashSet::with_capacity(inputs.bindings().len());
        let mut primary_texture = None;
        let mut primary_descriptor = None;
        for binding in inputs.bindings() {
            let InputResource::Texture(texture) = binding.resource else {
                return Err(ProcessingSessionError::UnsupportedCapability {
                    capability: SessionCapability::Buffers,
                });
            };
            if !dynamic_textures.insert(texture) {
                return Err(ProcessingSessionError::UnsupportedCapability {
                    capability: SessionCapability::AliasedDynamicInputs,
                });
            }
            let descriptor = Self::prepare_frame_input(&mut graph, texture)?;
            if binding.name == primary_input {
                primary_texture = Some(texture);
                primary_descriptor = Some(descriptor);
            }
            input_descriptors.push(descriptor);
            dynamic_inputs.push((binding.name.clone(), texture));
        }
        let primary_texture =
            primary_texture.ok_or_else(|| ProcessingSessionError::NamedInputMismatch {
                index: 0,
                expected: Some(primary_input.to_owned()),
                actual: None,
            })?;
        let primary_descriptor = primary_descriptor.expect("primary binding set its descriptor");
        let differing_extent_inputs = match extent_policy {
            InputExtentPolicy::Independent => Vec::new(),
            InputExtentPolicy::Aligned => dynamic_inputs
                .iter()
                .zip(&input_descriptors)
                .filter_map(|((_, texture), descriptor)| {
                    (descriptor.extent != primary_descriptor.extent)
                        .then_some((*texture, *descriptor))
                })
                .collect(),
        };
        let all_scalar_planes = input_descriptors.iter().all(|descriptor| {
            matches!(
                descriptor.format,
                PixelFormat::R16Float | PixelFormat::R32Float
            )
        });
        let descriptors_share_format = input_descriptors
            .iter()
            .all(|descriptor| descriptor.format == primary_descriptor.format);
        for descriptor in input_descriptors {
            if !descriptors_share_format && !all_scalar_planes {
                return Err(ProcessingSessionError::InputDescriptorMismatch {
                    expected: primary_descriptor,
                    actual: descriptor,
                });
            }
        }
        let mut session = Self::new_outputs_internal_with_input_extents(
            graph,
            primary_texture,
            outputs,
            capacity,
            None,
            None,
            None,
            primary_descriptor,
            differing_extent_inputs,
        )?;
        session.dynamic_inputs = dynamic_inputs;
        Ok(session)
    }

    /// Creates a bounded multi-output session after known payload preflight and before backend
    /// creation.
    pub fn new_outputs_with_known_payload_budget(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        outputs: GraphOutputs,
        capacity: usize,
        budget: KnownPayloadBudget,
    ) -> Result<Self, ProcessingSessionError> {
        Self::new_outputs_internal(graph, input, outputs, capacity, Some(budget), None, None)
    }

    /// Creates a capacity-one Object Marker session that executes upstream CCL, paged watershed,
    /// and the declared contour suffix as one pollable operation.
    ///
    /// Intermediate graph outputs are never published. The caller polls
    /// [`Self::poll_outputs_completed`] until the final labels and contours are available. The
    /// three limits are checked before the first backend is created; they account for known plan,
    /// readback-staging, and host payloads, but exclude allocator slack and opaque driver memory.
    pub fn new_object_marker_paged(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: ObjectMarkerOutput,
        options: ObjectMarkerPagedOptions,
    ) -> Result<Self, ProcessingSessionError> {
        let extent = output.watershed_inputs.extent;
        if extent != output.extent {
            return Err(ProcessingSessionError::ObjectMarkerPagedInvalidContract);
        }
        let pixels = u64::from(extent.width)
            .checked_mul(u64::from(extent.height))
            .filter(|pixels| *pixels > 0 && *pixels <= u64::from(u32::MAX))
            .ok_or(ProcessingSessionError::ObjectMarkerPagedInvalidContract)?;
        let label_bytes = pixels
            .checked_add(1)
            .and_then(|words| words.checked_mul(4))
            .ok_or(ProcessingSessionError::ObjectMarkerPagedInvalidContract)?;
        let scratch_payload = pixels
            .checked_mul(8)
            .ok_or(ProcessingSessionError::ObjectMarkerPagedInvalidContract)?;
        if scratch_payload > options.maximum_scratch_payload_bytes {
            return Err(ProcessingSessionError::KnownPayloadBudgetExceeded {
                category: KnownPayloadBudgetCategory::ScratchStorage,
                current_bytes: 0,
                requested_bytes: scratch_payload,
                maximum_bytes: options.maximum_scratch_payload_bytes,
            });
        }
        let contours = output.contours;
        if contours.is_some_and(|contours| {
            contours.label_buffer != Some(output.labels_and_status)
                || contours.width != extent.width
                || contours.height != extent.height
                || graph
                    .buffer_desc(contours.buffer)
                    .is_none_or(|descriptor| descriptor.size != contours.byte_len)
        }) || graph
            .texture_desc(input)
            .is_none_or(|descriptor| descriptor.extent != extent)
            || graph
                .texture_desc(output.watershed_inputs.foreground)
                .is_none_or(|descriptor| {
                    descriptor.extent != extent
                        || descriptor.format != fluxen_core::PixelFormat::Rgba8
                })
            || graph
                .buffer_desc(output.labels_and_status)
                .is_none_or(|descriptor| descriptor.size != label_bytes)
            || graph
                .buffer_desc(output.watershed_inputs.components_and_status)
                .is_none_or(|descriptor| descriptor.size != label_bytes)
            || graph
                .buffer_desc(output.watershed_inputs.markers_and_status)
                .is_none_or(|descriptor| descriptor.size != label_bytes)
        {
            return Err(ProcessingSessionError::ObjectMarkerPagedInvalidContract);
        }

        let host_bound = pixels
            .checked_mul(96)
            .and_then(|bytes| bytes.checked_add(4096))
            .ok_or(ProcessingSessionError::ObjectMarkerPagedInvalidContract)?;
        if host_bound > options.maximum_host_payload_bytes {
            return Err(ProcessingSessionError::KnownPayloadBudgetExceeded {
                category: KnownPayloadBudgetCategory::HostOwned,
                current_bytes: 0,
                requested_bytes: host_bound,
                maximum_bytes: options.maximum_host_payload_bytes,
            });
        }
        let contour_staging = label_bytes
            .checked_add(contours.map(|contours| contours.byte_len).unwrap_or(4))
            .ok_or(ProcessingSessionError::ObjectMarkerPagedInvalidContract)?;
        if contour_staging > options.maximum_transfer_staging_bytes {
            return Err(ProcessingSessionError::KnownPayloadBudgetExceeded {
                category: KnownPayloadBudgetCategory::TransferStaging,
                current_bytes: 0,
                requested_bytes: contour_staging,
                maximum_bytes: options.maximum_transfer_staging_bytes,
            });
        }

        let upstream_outputs = GraphOutputs::try_new(vec![
            OutputBinding::new(
                "foreground",
                OutputResource::Texture(output.watershed_inputs.foreground),
            ),
            OutputBinding::new(
                "components_and_status",
                OutputResource::Buffer(output.watershed_inputs.components_and_status),
            ),
            OutputBinding::new(
                "markers_and_status",
                OutputResource::Buffer(output.watershed_inputs.markers_and_status),
            ),
        ])
        .expect("paged Object Marker output names are unique and non-empty");
        // The complete node plan is an independent reservation check. The phase ledger below also
        // accounts for child backends that overlap the retained upstream session.
        let (compiled_plan, output_ranges, full_gpu_payload) =
            Self::compile_outputs_plan_with_full_estimate(graph, input, &upstream_outputs)?;
        if full_gpu_payload > options.maximum_gpu_payload_bytes {
            return Err(ProcessingSessionError::PlanPayloadBudgetExceeded {
                limit_bytes: options.maximum_gpu_payload_bytes,
                estimated_bytes: full_gpu_payload,
            });
        }
        let upstream_gpu_payload = compiled_plan
            .plan
            .known_execution_payload_estimate(&[])
            .map_err(ProcessingSessionError::PayloadEstimate)?
            .total_bytes;
        let (page_width, page_height) = crate::watershed_page_session::page_shape_for(
            output.extent.width,
            output.extent.height,
        );
        let page_gpu_payload =
            crate::watershed_page_session::known_page_gpu_payload_bytes(page_width, page_height)?;
        // The original plan contains the complete contour stage and is a conservative upper bound
        // for its isolated child plan, including the duplicated uploaded image and label buffer.
        let contour_gpu_payload = if contours.is_some() {
            full_gpu_payload
        } else {
            0
        };
        let peak_gpu_payload = paged_object_marker_peak_gpu_payload_bytes(
            upstream_gpu_payload,
            page_gpu_payload,
            contour_gpu_payload,
        )?;
        if peak_gpu_payload > options.maximum_gpu_payload_bytes {
            return Err(ProcessingSessionError::PlanPayloadBudgetExceeded {
                limit_bytes: options.maximum_gpu_payload_bytes,
                estimated_bytes: peak_gpu_payload,
            });
        }
        let page_staging = u64::from(16_u32 * 16 * 4);
        if page_staging > options.maximum_transfer_staging_bytes {
            return Err(ProcessingSessionError::KnownPayloadBudgetExceeded {
                category: KnownPayloadBudgetCategory::TransferStaging,
                current_bytes: 0,
                requested_bytes: page_staging,
                maximum_bytes: options.maximum_transfer_staging_bytes,
            });
        }
        let budget = KnownPayloadBudget {
            max_active_gpu_payload_bytes: options.maximum_gpu_payload_bytes,
            max_transfer_staging_bytes: options.maximum_transfer_staging_bytes,
            max_host_owned_payload_bytes: options.maximum_host_payload_bytes,
            max_idle_backend_pool_payload_bytes: 0,
        };
        Self::validate_compiled_outputs_budget(
            &compiled_plan,
            &upstream_outputs,
            &output_ranges,
            1,
            None,
            0,
            budget,
        )?;

        let mut backend = WgpuBackend::new()?.with_max_in_flight(1)?;
        backend.set_idle_pool_budget_bytes(Some(0));
        Ok(Self {
            runtime: SessionRuntime::Local(Executor::new(backend)),
            compiled_plan,
            pending: VecDeque::new(),
            pending_output_batches: VecDeque::new(),
            input_pool: Vec::new(),
            dynamic_inputs: Vec::new(),
            capacity: 1,
            temporal: None,
            buffer_output: None,
            buffer_output_stream: None,
            output_bindings: upstream_outputs,
            output_ranges,
            output_readback_regions: HashMap::new(),
            host_staged: false,
            known_payload_budget: Some(budget),
            object_marker_paged: Some(Box::new(ObjectMarkerPagedPipeline {
                output,
                options,
                phase: ObjectMarkerPagedPhase::Ready,
                cancellation: CancellationToken::new(),
                #[cfg(all(test, feature = "internal-candidate-tests"))]
                watershed_generation_limit_for_test: None,
                #[cfg(all(test, feature = "internal-candidate-tests"))]
                inject_page_readback_failure_for_test: false,
            })),
            selectable_output_source: None,
        })
    }

    /// Checks the raw-page Object Marker contract and caller budgets without creating a backend,
    /// reading a source page, creating scratch, or beginning the sink. The estimate is an upper
    /// bound across the paged route and any resident route that may be selected after preparation.
    pub fn preflight_object_marker_out_of_core(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: ObjectMarkerOutput,
        descriptor: FrameDesc,
        options: ObjectMarkerOutOfCoreOptions,
    ) -> Result<ObjectMarkerOutOfCorePayloadEstimate, ObjectMarkerOutOfCoreSessionError> {
        let paged = Self::preflight_object_marker_out_of_core_ref(
            &graph,
            input,
            output,
            descriptor,
            options.clone(),
        )?;
        let pixel_count = u64::from(descriptor.image.extent.width)
            .checked_mul(u64::from(descriptor.image.extent.height))
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        if pixel_count < 57_600 {
            return Ok(paged);
        }
        let resident = ObjectMarkerOutOfCoreWorker::estimate_resident_candidate(
            descriptor.image.extent.width,
            descriptor.image.extent.height,
            &options,
            paged,
            4,
            1,
        )
        .unwrap_or(paged);
        let estimate = paged.maximum_across_routes(resident)?;
        for (kind, required_bytes, maximum_bytes) in [
            (
                ObjectMarkerOutOfCoreBudgetKind::ScratchStorage,
                estimate.scratch_bytes,
                options.maximum_scratch_payload_bytes,
            ),
            (
                ObjectMarkerOutOfCoreBudgetKind::HostWorkingSet,
                estimate.host_bytes,
                options.maximum_host_payload_bytes,
            ),
            (
                ObjectMarkerOutOfCoreBudgetKind::GpuPayload,
                estimate.gpu_bytes,
                options.maximum_gpu_payload_bytes,
            ),
            (
                ObjectMarkerOutOfCoreBudgetKind::TransferStaging,
                estimate.transfer_staging_bytes,
                options.maximum_transfer_staging_bytes,
            ),
            (
                ObjectMarkerOutOfCoreBudgetKind::ContourScratch,
                estimate.contour_scratch_bytes,
                options.maximum_contour_scratch_bytes,
            ),
            (
                ObjectMarkerOutOfCoreBudgetKind::ContourResult,
                estimate.contour_result_bytes,
                options.maximum_contour_result_bytes,
            ),
            (
                ObjectMarkerOutOfCoreBudgetKind::AggregateKnownPayload,
                estimate.total_known_payload_bytes,
                options.maximum_total_known_payload_bytes,
            ),
        ] {
            if required_bytes > maximum_bytes {
                return Err(ObjectMarkerOutOfCoreSessionError::BudgetExceeded {
                    kind,
                    required_bytes,
                    maximum_bytes,
                });
            }
        }
        Ok(estimate)
    }

    /// Preflights the experimental layered-frontier OOC watershed candidate without creating a
    /// backend or touching source, sink, or scratch state.
    #[cfg(feature = "internal-candidate-tests")]
    pub fn preflight_object_marker_frontier_candidate(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: ObjectMarkerOutput,
        descriptor: FrameDesc,
        options: ObjectMarkerOutOfCoreOptions,
    ) -> Result<ObjectMarkerOutOfCorePayloadEstimate, ObjectMarkerOutOfCoreSessionError> {
        let mut unbounded_options = options.clone();
        unbounded_options.maximum_scratch_payload_bytes = u64::MAX;
        unbounded_options.maximum_host_payload_bytes = u64::MAX;
        unbounded_options.maximum_gpu_payload_bytes = u64::MAX;
        unbounded_options.maximum_transfer_staging_bytes = u64::MAX;
        unbounded_options.maximum_contour_scratch_bytes = u64::MAX;
        unbounded_options.maximum_contour_result_bytes = u64::MAX;
        unbounded_options.maximum_total_known_payload_bytes = u64::MAX;
        let baseline = Self::preflight_object_marker_out_of_core_ref(
            &graph,
            input,
            output,
            descriptor,
            unbounded_options,
        )?;
        ObjectMarkerOutOfCoreWorker::estimate_frontier_candidate(
            descriptor.image.extent.width,
            descriptor.image.extent.height,
            &options,
            baseline,
        )
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[doc(hidden)]
    pub fn preflight_object_marker_resident_candidate(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: ObjectMarkerOutput,
        descriptor: FrameDesc,
        options: ObjectMarkerOutOfCoreOptions,
    ) -> Result<ObjectMarkerOutOfCorePayloadEstimate, ObjectMarkerOutOfCoreSessionError> {
        Self::preflight_object_marker_resident_candidate_with_repeat_group(
            graph, input, output, descriptor, options, 4,
        )
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[doc(hidden)]
    pub fn preflight_object_marker_resident_candidate_with_repeat_group(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: ObjectMarkerOutput,
        descriptor: FrameDesc,
        options: ObjectMarkerOutOfCoreOptions,
        chunks_per_submission: u32,
    ) -> Result<ObjectMarkerOutOfCorePayloadEstimate, ObjectMarkerOutOfCoreSessionError> {
        Self::preflight_object_marker_resident_candidate_with_temporal_block(
            graph,
            input,
            output,
            descriptor,
            options,
            chunks_per_submission,
            1,
        )
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[doc(hidden)]
    pub fn preflight_object_marker_resident_candidate_with_temporal_block(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: ObjectMarkerOutput,
        descriptor: FrameDesc,
        options: ObjectMarkerOutOfCoreOptions,
        chunks_per_submission: u32,
        temporal_steps: u32,
    ) -> Result<ObjectMarkerOutOfCorePayloadEstimate, ObjectMarkerOutOfCoreSessionError> {
        if ![1, 2, 4].contains(&chunks_per_submission) {
            return Err(ObjectMarkerOutOfCoreSessionError::InvalidInput);
        }
        if ![1, 2].contains(&temporal_steps) {
            return Err(ObjectMarkerOutOfCoreSessionError::InvalidInput);
        }
        let mut unbounded_options = options.clone();
        unbounded_options.maximum_scratch_payload_bytes = u64::MAX;
        unbounded_options.maximum_host_payload_bytes = u64::MAX;
        unbounded_options.maximum_gpu_payload_bytes = u64::MAX;
        unbounded_options.maximum_transfer_staging_bytes = u64::MAX;
        unbounded_options.maximum_contour_scratch_bytes = u64::MAX;
        unbounded_options.maximum_contour_result_bytes = u64::MAX;
        unbounded_options.maximum_total_known_payload_bytes = u64::MAX;
        let baseline = Self::preflight_object_marker_out_of_core_ref(
            &graph,
            input,
            output,
            descriptor,
            unbounded_options,
        )?;
        ObjectMarkerOutOfCoreWorker::estimate_resident_candidate(
            descriptor.image.extent.width,
            descriptor.image.extent.height,
            &options,
            baseline,
            chunks_per_submission,
            temporal_steps,
        )
    }

    fn preflight_object_marker_out_of_core_ref(
        graph: &RenderGraph,
        input: fluxen_gpu::TextureId,
        output: ObjectMarkerOutput,
        descriptor: FrameDesc,
        options: ObjectMarkerOutOfCoreOptions,
    ) -> Result<ObjectMarkerOutOfCorePayloadEstimate, ObjectMarkerOutOfCoreSessionError> {
        let extent = descriptor.image.extent;
        let pixels = u64::from(extent.width)
            .checked_mul(u64::from(extent.height))
            .filter(|pixels| *pixels > 0 && *pixels <= u64::from(u32::MAX))
            .ok_or(ObjectMarkerOutOfCoreSessionError::InvalidInput)?;
        let label_bytes = pixels
            .checked_add(1)
            .and_then(|words| words.checked_mul(4))
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        let input_format = descriptor.image.format;
        if descriptor.image.dimension != ResourceDimension::D2
            || extent.depth != 1
            || !matches!(
                input_format,
                PixelFormat::Rgba8
                    | PixelFormat::Rgba16
                    | PixelFormat::Rgba16Float
                    | PixelFormat::Rgba32Float
            )
            || graph.texture_desc(input) != Some(descriptor.image)
            || output.extent != extent
            || output.watershed_inputs.extent != extent
            || output.config.include_contours != output.contours.is_some()
            || graph
                .texture_desc(output.watershed_inputs.foreground)
                .is_none_or(|desc| desc.extent != extent || desc.format != PixelFormat::Rgba8)
            || [
                output.labels_and_status,
                output.watershed_inputs.components_and_status,
                output.watershed_inputs.markers_and_status,
            ]
            .into_iter()
            .any(|buffer| {
                graph
                    .buffer_desc(buffer)
                    .is_none_or(|desc| desc.size != label_bytes)
            })
            || output.contours.is_some_and(|contours| {
                contours.label_buffer != Some(output.labels_and_status)
                    || contours.width != extent.width
                    || contours.height != extent.height
                    || graph
                        .buffer_desc(contours.buffer)
                        .is_none_or(|desc| desc.size != contours.byte_len)
            })
        {
            return Err(ObjectMarkerOutOfCoreSessionError::InvalidGraph);
        }
        if options.page_width == 0
            || options.page_height == 0
            || !options.scratch_directory.is_dir()
        {
            return Err(if options.scratch_directory.is_dir() {
                ObjectMarkerOutOfCoreSessionError::InvalidInput
            } else {
                ObjectMarkerOutOfCoreSessionError::ScratchDirectoryUnavailable
            });
        }
        ObjectMarkerOutOfCoreWorker::estimate(
            extent.width,
            extent.height,
            input_format,
            output.config,
            output.config.include_contours,
            &options,
        )
    }

    /// Creates a capacity-one GraphSession whose worker owns raw pages, scratch stages, GPU
    /// watershed execution, and one atomic final labels/contours transaction.
    pub fn new_object_marker_out_of_core<S, K>(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: ObjectMarkerOutput,
        descriptor: FrameDesc,
        source: S,
        sink: K,
        options: ObjectMarkerOutOfCoreOptions,
    ) -> Result<Self, ObjectMarkerOutOfCoreSessionError>
    where
        S: ObjectMarkerOutOfCorePageSource,
        K: ObjectMarkerOutOfCoreResultSink,
    {
        let estimate = Self::preflight_object_marker_out_of_core_ref(
            &graph,
            input,
            output,
            descriptor,
            options.clone(),
        )?;
        let resident_estimate = ObjectMarkerOutOfCoreWorker::estimate_resident_candidate(
            descriptor.image.extent.width,
            descriptor.image.extent.height,
            &options,
            estimate,
            4,
            1,
        )
        .ok();
        Self::new_object_marker_out_of_core_with_estimate(
            descriptor,
            output,
            source,
            sink,
            options,
            (estimate, ObjectMarkerOutOfCoreWatershedSolver::Jacobi, true),
            resident_estimate,
            #[cfg(feature = "internal-candidate-tests")]
            ObjectMarkerOutOfCoreTestInjections::default(),
        )
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[doc(hidden)]
    pub fn preflight_object_marker_out_of_core_paged_baseline_for_bench(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: ObjectMarkerOutput,
        descriptor: FrameDesc,
        options: ObjectMarkerOutOfCoreOptions,
    ) -> Result<ObjectMarkerOutOfCorePayloadEstimate, ObjectMarkerOutOfCoreSessionError> {
        Self::preflight_object_marker_out_of_core_ref(&graph, input, output, descriptor, options)
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[doc(hidden)]
    pub fn new_object_marker_out_of_core_paged_baseline_for_bench<S, K>(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: ObjectMarkerOutput,
        descriptor: FrameDesc,
        source: S,
        sink: K,
        options: ObjectMarkerOutOfCoreOptions,
    ) -> Result<Self, ObjectMarkerOutOfCoreSessionError>
    where
        S: ObjectMarkerOutOfCorePageSource,
        K: ObjectMarkerOutOfCoreResultSink,
    {
        let estimate = Self::preflight_object_marker_out_of_core_ref(
            &graph,
            input,
            output,
            descriptor,
            options.clone(),
        )?;
        Self::new_object_marker_out_of_core_with_estimate(
            descriptor,
            output,
            source,
            sink,
            options,
            (
                estimate,
                ObjectMarkerOutOfCoreWatershedSolver::Jacobi,
                false,
            ),
            None,
            ObjectMarkerOutOfCoreTestInjections::default(),
        )
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[doc(hidden)]
    pub fn new_object_marker_out_of_core_auto_baseline_for_bench<S, K>(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: ObjectMarkerOutput,
        descriptor: FrameDesc,
        source: S,
        sink: K,
        options: ObjectMarkerOutOfCoreOptions,
    ) -> Result<Self, ObjectMarkerOutOfCoreSessionError>
    where
        S: ObjectMarkerOutOfCorePageSource,
        K: ObjectMarkerOutOfCoreResultSink,
    {
        let estimate = Self::preflight_object_marker_out_of_core_ref(
            &graph,
            input,
            output,
            descriptor,
            options.clone(),
        )?;
        let resident_estimate = ObjectMarkerOutOfCoreWorker::estimate_resident_candidate(
            descriptor.image.extent.width,
            descriptor.image.extent.height,
            &options,
            estimate,
            4,
            1,
        )
        .ok();
        Self::new_object_marker_out_of_core_with_estimate(
            descriptor,
            output,
            source,
            sink,
            options,
            (
                estimate,
                ObjectMarkerOutOfCoreWatershedSolver::Jacobi,
                false,
            ),
            resident_estimate,
            ObjectMarkerOutOfCoreTestInjections::default(),
        )
    }

    /// Creates a default Jacobi OOC session with one injected queue submission rejection.
    #[cfg(feature = "internal-candidate-tests")]
    #[doc(hidden)]
    pub fn new_object_marker_out_of_core_with_submit_failure_for_test<S, K>(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: ObjectMarkerOutput,
        descriptor: FrameDesc,
        source: S,
        sink: K,
        options: ObjectMarkerOutOfCoreOptions,
    ) -> Result<Self, ObjectMarkerOutOfCoreSessionError>
    where
        S: ObjectMarkerOutOfCorePageSource,
        K: ObjectMarkerOutOfCoreResultSink,
    {
        let estimate = Self::preflight_object_marker_out_of_core_ref(
            &graph,
            input,
            output,
            descriptor,
            options.clone(),
        )?;
        Self::new_object_marker_out_of_core_with_estimate(
            descriptor,
            output,
            source,
            sink,
            options,
            (
                estimate,
                ObjectMarkerOutOfCoreWatershedSolver::Jacobi,
                false,
            ),
            None,
            ObjectMarkerOutOfCoreTestInjections {
                readback_failure: false,
                submit_failure: true,
            },
        )
    }

    /// Runs the internal layered-frontier watershed candidate through the complete OOC worker.
    #[cfg(feature = "internal-candidate-tests")]
    pub fn new_object_marker_out_of_core_frontier_candidate<S, K>(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: ObjectMarkerOutput,
        descriptor: FrameDesc,
        source: S,
        sink: K,
        options: ObjectMarkerOutOfCoreOptions,
    ) -> Result<Self, ObjectMarkerOutOfCoreSessionError>
    where
        S: ObjectMarkerOutOfCorePageSource,
        K: ObjectMarkerOutOfCoreResultSink,
    {
        let estimate = Self::preflight_object_marker_frontier_candidate(
            graph,
            input,
            output,
            descriptor,
            options.clone(),
        )?;
        Self::new_object_marker_out_of_core_with_estimate(
            descriptor,
            output,
            source,
            sink,
            options,
            (
                estimate,
                ObjectMarkerOutOfCoreWatershedSolver::LayeredFrontierCandidate,
                false,
            ),
            None,
            #[cfg(feature = "internal-candidate-tests")]
            ObjectMarkerOutOfCoreTestInjections::default(),
        )
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[doc(hidden)]
    pub fn new_object_marker_out_of_core_resident_candidate<S, K>(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: ObjectMarkerOutput,
        descriptor: FrameDesc,
        source: S,
        sink: K,
        options: ObjectMarkerOutOfCoreOptions,
    ) -> Result<Self, ObjectMarkerOutOfCoreSessionError>
    where
        S: ObjectMarkerOutOfCorePageSource,
        K: ObjectMarkerOutOfCoreResultSink,
    {
        Self::new_object_marker_out_of_core_resident_candidate_with_repeat_group(
            graph, input, output, descriptor, source, sink, options, 4,
        )
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn new_object_marker_out_of_core_resident_candidate_with_repeat_group<S, K>(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: ObjectMarkerOutput,
        descriptor: FrameDesc,
        source: S,
        sink: K,
        options: ObjectMarkerOutOfCoreOptions,
        chunks_per_submission: u32,
    ) -> Result<Self, ObjectMarkerOutOfCoreSessionError>
    where
        S: ObjectMarkerOutOfCorePageSource,
        K: ObjectMarkerOutOfCoreResultSink,
    {
        Self::new_object_marker_out_of_core_resident_candidate_with_temporal_block(
            graph,
            input,
            output,
            descriptor,
            source,
            sink,
            options,
            chunks_per_submission,
            1,
        )
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn new_object_marker_out_of_core_resident_candidate_with_temporal_block<S, K>(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: ObjectMarkerOutput,
        descriptor: FrameDesc,
        source: S,
        sink: K,
        options: ObjectMarkerOutOfCoreOptions,
        chunks_per_submission: u32,
        temporal_steps: u32,
    ) -> Result<Self, ObjectMarkerOutOfCoreSessionError>
    where
        S: ObjectMarkerOutOfCorePageSource,
        K: ObjectMarkerOutOfCoreResultSink,
    {
        let estimate = Self::preflight_object_marker_resident_candidate_with_temporal_block(
            graph,
            input,
            output,
            descriptor,
            options.clone(),
            chunks_per_submission,
            temporal_steps,
        )?;
        Self::new_object_marker_out_of_core_with_estimate(
            descriptor,
            output,
            source,
            sink,
            options,
            (
                estimate,
                ObjectMarkerOutOfCoreWatershedSolver::ResidentJacobiCandidate {
                    chunks_per_submission,
                    temporal_steps,
                },
                false,
            ),
            None,
            #[cfg(feature = "internal-candidate-tests")]
            ObjectMarkerOutOfCoreTestInjections::default(),
        )
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[doc(hidden)]
    pub fn new_object_marker_out_of_core_resident_candidate_with_readback_failure_for_test<S, K>(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: ObjectMarkerOutput,
        descriptor: FrameDesc,
        source: S,
        sink: K,
        options: ObjectMarkerOutOfCoreOptions,
    ) -> Result<Self, ObjectMarkerOutOfCoreSessionError>
    where
        S: ObjectMarkerOutOfCorePageSource,
        K: ObjectMarkerOutOfCoreResultSink,
    {
        let estimate = Self::preflight_object_marker_resident_candidate(
            graph,
            input,
            output,
            descriptor,
            options.clone(),
        )?;
        Self::new_object_marker_out_of_core_with_estimate(
            descriptor,
            output,
            source,
            sink,
            options,
            (
                estimate,
                ObjectMarkerOutOfCoreWatershedSolver::ResidentJacobiCandidate {
                    chunks_per_submission: 4,
                    temporal_steps: 1,
                },
                false,
            ),
            None,
            ObjectMarkerOutOfCoreTestInjections {
                readback_failure: true,
                submit_failure: false,
            },
        )
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[doc(hidden)]
    pub fn new_object_marker_out_of_core_resident_candidate_with_submit_failure_for_test<S, K>(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: ObjectMarkerOutput,
        descriptor: FrameDesc,
        source: S,
        sink: K,
        options: ObjectMarkerOutOfCoreOptions,
    ) -> Result<Self, ObjectMarkerOutOfCoreSessionError>
    where
        S: ObjectMarkerOutOfCorePageSource,
        K: ObjectMarkerOutOfCoreResultSink,
    {
        let estimate = Self::preflight_object_marker_resident_candidate(
            graph,
            input,
            output,
            descriptor,
            options.clone(),
        )?;
        Self::new_object_marker_out_of_core_with_estimate(
            descriptor,
            output,
            source,
            sink,
            options,
            (
                estimate,
                ObjectMarkerOutOfCoreWatershedSolver::ResidentJacobiCandidate {
                    chunks_per_submission: 4,
                    temporal_steps: 1,
                },
                false,
            ),
            None,
            ObjectMarkerOutOfCoreTestInjections {
                readback_failure: false,
                submit_failure: true,
            },
        )
    }

    /// Creates an internal candidate session with one injected watershed page readback error.
    #[cfg(feature = "internal-candidate-tests")]
    #[doc(hidden)]
    pub fn new_object_marker_out_of_core_frontier_candidate_with_readback_failure_for_test<S, K>(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: ObjectMarkerOutput,
        descriptor: FrameDesc,
        source: S,
        sink: K,
        options: ObjectMarkerOutOfCoreOptions,
    ) -> Result<Self, ObjectMarkerOutOfCoreSessionError>
    where
        S: ObjectMarkerOutOfCorePageSource,
        K: ObjectMarkerOutOfCoreResultSink,
    {
        let estimate = Self::preflight_object_marker_frontier_candidate(
            graph,
            input,
            output,
            descriptor,
            options.clone(),
        )?;
        Self::new_object_marker_out_of_core_with_estimate(
            descriptor,
            output,
            source,
            sink,
            options,
            (
                estimate,
                ObjectMarkerOutOfCoreWatershedSolver::LayeredFrontierCandidate,
                false,
            ),
            None,
            ObjectMarkerOutOfCoreTestInjections {
                readback_failure: true,
                submit_failure: false,
            },
        )
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[doc(hidden)]
    pub fn new_object_marker_out_of_core_full_frame_hybrid_candidate_for_test<S, K>(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: ObjectMarkerOutput,
        descriptor: FrameDesc,
        source: S,
        sink: K,
        options: ObjectMarkerOutOfCoreOptions,
    ) -> Result<Self, ObjectMarkerOutOfCoreSessionError>
    where
        S: ObjectMarkerOutOfCorePageSource,
        K: ObjectMarkerOutOfCoreResultSink,
    {
        Self::new_full_frame_hybrid_candidate_for_test(
            graph, input, output, descriptor, source, sink, options, false,
        )
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[doc(hidden)]
    pub fn new_object_marker_out_of_core_full_frame_hybrid_candidate_with_readback_failure_for_test<
        S,
        K,
    >(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: ObjectMarkerOutput,
        descriptor: FrameDesc,
        source: S,
        sink: K,
        options: ObjectMarkerOutOfCoreOptions,
    ) -> Result<Self, ObjectMarkerOutOfCoreSessionError>
    where
        S: ObjectMarkerOutOfCorePageSource,
        K: ObjectMarkerOutOfCoreResultSink,
    {
        Self::new_full_frame_hybrid_candidate_for_test(
            graph, input, output, descriptor, source, sink, options, true,
        )
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[allow(clippy::too_many_arguments)]
    fn new_full_frame_hybrid_candidate_for_test<S, K>(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: ObjectMarkerOutput,
        descriptor: FrameDesc,
        source: S,
        sink: K,
        options: ObjectMarkerOutOfCoreOptions,
        inject_readback_failure: bool,
    ) -> Result<Self, ObjectMarkerOutOfCoreSessionError>
    where
        S: ObjectMarkerOutOfCorePageSource,
        K: ObjectMarkerOutOfCoreResultSink,
    {
        let estimate = Self::preflight_object_marker_out_of_core_ref(
            &graph,
            input,
            output,
            descriptor,
            options.clone(),
        )?;
        Self::new_object_marker_out_of_core_with_estimate(
            descriptor,
            output,
            source,
            sink,
            options,
            (
                estimate,
                if inject_readback_failure {
                    ObjectMarkerOutOfCoreWatershedSolver::FullFrameHybridCandidateReadbackFailure
                } else {
                    ObjectMarkerOutOfCoreWatershedSolver::FullFrameHybridCandidate
                },
                false,
            ),
            None,
            ObjectMarkerOutOfCoreTestInjections::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_object_marker_out_of_core_with_estimate<S, K>(
        descriptor: FrameDesc,
        output: ObjectMarkerOutput,
        source: S,
        sink: K,
        options: ObjectMarkerOutOfCoreOptions,
        execution: (
            ObjectMarkerOutOfCorePayloadEstimate,
            ObjectMarkerOutOfCoreWatershedSolver,
            bool,
        ),
        resident_estimate: Option<ObjectMarkerOutOfCorePayloadEstimate>,
        #[cfg(feature = "internal-candidate-tests")]
        test_injections: ObjectMarkerOutOfCoreTestInjections,
    ) -> Result<Self, ObjectMarkerOutOfCoreSessionError>
    where
        S: ObjectMarkerOutOfCorePageSource,
        K: ObjectMarkerOutOfCoreResultSink,
    {
        let (estimate, watershed_solver, auto_hybrid_enabled) = execution;
        let shared_reservation = options
            .shared_resource_budget
            .as_ref()
            .map(|budget| budget.reserve(estimate.total_known_payload_bytes))
            .transpose()?;
        let placeholder_descriptor = descriptor.image;
        let mut placeholder_graph = RenderGraph::new();
        let placeholder_texture = placeholder_graph
            .import_texture(placeholder_descriptor)
            .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
        let placeholder_plan = placeholder_graph
            .finish()
            .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
        let compiled_plan = CompiledPlan {
            plan: placeholder_plan,
            input: placeholder_texture,
            output: placeholder_texture,
            output_desc: placeholder_descriptor,
        };
        let bindings = GraphOutputs::try_new(vec![OutputBinding::new(
            "out_of_core_preflight",
            OutputResource::Texture(placeholder_texture),
        )])
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
        let worker = ObjectMarkerOutOfCoreWorker::spawn(
            source,
            sink,
            ObjectMarkerOutOfCoreJob {
                width: descriptor.image.extent.width,
                height: descriptor.image.extent.height,
                format: descriptor.image.format,
                descriptor,
                config: output.config,
                output,
                options,
                estimate,
                resident_estimate,
                watershed_solver,
                auto_hybrid_enabled,
                #[cfg(feature = "internal-candidate-tests")]
                test_injections,
            },
            shared_reservation,
        )?;
        Ok(Self {
            runtime: SessionRuntime::OutOfCore(worker),
            compiled_plan,
            pending: VecDeque::new(),
            pending_output_batches: VecDeque::new(),
            input_pool: Vec::new(),
            dynamic_inputs: Vec::new(),
            capacity: 1,
            temporal: None,
            buffer_output: None,
            buffer_output_stream: None,
            output_bindings: bindings,
            output_ranges: vec![None],
            output_readback_regions: HashMap::new(),
            host_staged: false,
            known_payload_budget: None,
            object_marker_paged: None,
            selectable_output_source: None,
        })
    }

    /// Polls the out-of-core worker's coalesced progress or terminal transaction result.
    ///
    /// The terminal result or error is delivered once. Later polls return `Ok(None)`.
    pub fn poll_object_marker_out_of_core(
        &mut self,
    ) -> Result<Option<ObjectMarkerOutOfCoreEvent>, ObjectMarkerOutOfCoreSessionError> {
        match &mut self.runtime {
            SessionRuntime::OutOfCore(worker) => worker.poll(),
            SessionRuntime::Local(_) => {
                Err(ObjectMarkerOutOfCoreSessionError::UnsupportedSessionOperation)
            }
        }
    }

    /// Requests cooperative cancellation of the out-of-core worker.
    pub fn cancel_object_marker_out_of_core(
        &mut self,
    ) -> Result<(), ObjectMarkerOutOfCoreSessionError> {
        match &self.runtime {
            SessionRuntime::OutOfCore(worker) => {
                worker.cancel();
                Ok(())
            }
            SessionRuntime::Local(_) => {
                Err(ObjectMarkerOutOfCoreSessionError::UnsupportedSessionOperation)
            }
        }
    }

    fn new_outputs_internal(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        outputs: GraphOutputs,
        capacity: usize,
        budget: Option<KnownPayloadBudget>,
        stream_page_bytes: Option<u64>,
        backend: Option<WgpuBackend>,
    ) -> Result<Self, ProcessingSessionError> {
        let primary_descriptor = graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        Self::new_outputs_internal_with_input_extents(
            graph,
            input,
            outputs,
            capacity,
            budget,
            stream_page_bytes,
            backend,
            primary_descriptor,
            Vec::new(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_outputs_internal_with_input_extents(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        outputs: GraphOutputs,
        capacity: usize,
        budget: Option<KnownPayloadBudget>,
        stream_page_bytes: Option<u64>,
        backend: Option<WgpuBackend>,
        primary_descriptor: TextureDesc,
        differing_extent_inputs: Vec<(fluxen_gpu::TextureId, TextureDesc)>,
    ) -> Result<Self, ProcessingSessionError> {
        if capacity == 0 {
            return Err(ProcessingSessionError::QueueFull { capacity });
        }
        let (compiled_plan, output_ranges) = Self::compile_outputs_plan(graph, input, &outputs)?;
        if !differing_extent_inputs.is_empty() {
            let aligned = aligned_blend_inputs(&compiled_plan.plan, input);
            if let Some((_, actual)) = differing_extent_inputs
                .into_iter()
                .find(|(texture, _)| !aligned.contains(texture))
            {
                return Err(ProcessingSessionError::InputDescriptorMismatch {
                    expected: primary_descriptor,
                    actual,
                });
            }
        }
        if let Some(budget) = budget {
            Self::validate_compiled_outputs_budget(
                &compiled_plan,
                &outputs,
                &output_ranges,
                capacity,
                stream_page_bytes,
                0,
                budget,
            )?;
        }
        let mut backend = match backend {
            Some(backend) => backend.with_max_in_flight(capacity)?,
            None => WgpuBackend::new()?.with_max_in_flight(capacity)?,
        };
        if let Some(budget) = budget {
            backend.set_idle_pool_budget_bytes(Some(budget.max_idle_backend_pool_payload_bytes));
        }
        Ok(Self {
            runtime: SessionRuntime::Local(Executor::new(backend)),
            compiled_plan,
            pending: VecDeque::new(),
            pending_output_batches: VecDeque::new(),
            input_pool: Vec::new(),
            dynamic_inputs: Vec::new(),
            capacity,
            temporal: None,
            buffer_output: None,
            buffer_output_stream: stream_page_bytes.map(BufferOutputStream::new),
            output_bindings: outputs,
            output_ranges,
            output_readback_regions: HashMap::new(),
            host_staged: false,
            known_payload_budget: budget,
            object_marker_paged: None,
            selectable_output_source: None,
        })
    }

    /// Creates a bounded session for a graph containing one host-staged external operation.
    ///
    /// This mode uses the existing wgpu backend and segmented executor. It performs explicit
    /// image/tensor readback and upload copies around the external provider and does not claim
    /// provider-native or zero-copy execution.
    pub fn new_host_staged(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: fluxen_gpu::TextureId,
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
            runtime: SessionRuntime::Local(Executor::new(backend)),
            compiled_plan,
            pending: VecDeque::new(),
            pending_output_batches: VecDeque::new(),
            input_pool: Vec::new(),
            dynamic_inputs: Vec::new(),
            capacity,
            temporal: None,
            buffer_output: None,
            buffer_output_stream: None,
            output_bindings: outputs,
            output_ranges: vec![None],
            output_readback_regions: HashMap::new(),
            host_staged: true,
            known_payload_budget: None,
            object_marker_paged: None,
            selectable_output_source: None,
        })
    }

    /// Prepares an unfinished graph for a stream of frames with one input and one output.
    ///
    /// Import the input from the first frame's descriptor. The session adds a frame-sized
    /// upload if needed, reuses a single existing upload and rejects duplicates. Each call
    /// to [`Self::process_frame`] supplies fresh pixels. Other uploads stay static.
    ///
    /// The input must be a single-layer 2D texture with one mip level and
    /// [`TextureUsage::COPY_DST`]. Choose a positive `capacity` for the maximum number
    /// of in-flight frames. Use one for synchronous processing.
    ///
    /// ```no_run
    /// use fluxen::graph::{GraphSession, ProcessingSessionError, RenderGraph, SobelNode};
    /// use fluxen::prelude::Frame;
    ///
    /// fn sobel_session(frame: &Frame) -> Result<GraphSession, ProcessingSessionError> {
    ///     let mut graph = RenderGraph::new();
    ///     let input = graph.import_texture(frame.descriptor().image)?;
    ///     let output = graph.attach(SobelNode::new(input))?;
    ///     GraphSession::for_frames(graph, input, output, 1)
    /// }
    /// ```
    pub fn for_frames(
        mut graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: fluxen_gpu::TextureId,
        capacity: usize,
    ) -> Result<Self, ProcessingSessionError> {
        if capacity == 0 {
            return Err(ProcessingSessionError::QueueFull { capacity });
        }
        Self::prepare_frame_input(&mut graph, input)?;
        Self::new(graph, input, output, capacity)
    }

    /// Compiles a neutral graph for the selected input and output resources.
    ///
    /// Declare an upload for the input with [`RenderGraph::add_upload`] before construction.
    /// Its bytes are replaced by each submitted frame. Pass the unfinished graph directly.
    /// Use [`Self::for_frames`] to have the session prepare the upload for you.
    pub fn new(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: fluxen_gpu::TextureId,
        capacity: usize,
    ) -> Result<Self, ProcessingSessionError> {
        let outputs = Self::single_texture_output(output);
        Self::new_outputs(graph, input, outputs, capacity).map_err(map_legacy_output_binding_error)
    }

    /// Creates a bounded session only when its selected execution payload fits `limit_bytes`.
    ///
    /// Budget validation completes before wgpu backend creation. The estimate covers logical
    /// texture slots, additional allocations for the selected output, graph buffers, and aligned
    /// uniform buffers; it excludes transfer staging, host retention, allocator overhead, and
    /// opaque driver residency.
    pub fn new_with_plan_payload_budget(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: fluxen_gpu::TextureId,
        capacity: usize,
        limit_bytes: u64,
    ) -> Result<Self, ProcessingSessionError> {
        if capacity == 0 {
            return Err(ProcessingSessionError::QueueFull { capacity });
        }
        let (compiled, _) =
            Self::compile_with_plan_payload_budget(graph, input, output, limit_bytes)?;
        Self::from_budgeted_plan(compiled, capacity)
    }

    /// Creates a bounded session only when estimated execution payload fits the capacity budget.
    ///
    /// The checked estimate is multiplied by `capacity` before creating the wgpu backend. It
    /// includes selected-output pinning and aligned uniforms, but excludes host vectors,
    /// transfer staging, idle pools, temporal-history ownership, and opaque driver residency.
    pub fn new_with_in_flight_plan_payload_budget(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: fluxen_gpu::TextureId,
        capacity: usize,
        limit_bytes: u64,
    ) -> Result<Self, ProcessingSessionError> {
        let (compiled, _) = Self::compile_with_in_flight_plan_payload_budget(
            graph,
            input,
            output,
            capacity,
            limit_bytes,
        )?;
        Self::from_budgeted_plan(compiled, capacity)
    }

    fn from_budgeted_plan(
        compiled_plan: CompiledPlan,
        capacity: usize,
    ) -> Result<Self, ProcessingSessionError> {
        let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
            "output",
            OutputResource::Texture(compiled_plan.output),
        )])
        .expect("single output binding has a valid name");
        let backend = WgpuBackend::new()?.with_max_in_flight(capacity)?;
        Ok(Self {
            runtime: SessionRuntime::Local(Executor::new(backend)),
            compiled_plan,
            pending: VecDeque::new(),
            pending_output_batches: VecDeque::new(),
            input_pool: Vec::new(),
            dynamic_inputs: Vec::new(),
            capacity,
            temporal: None,
            buffer_output: None,
            buffer_output_stream: None,
            output_bindings: outputs,
            output_ranges: vec![None],
            output_readback_regions: HashMap::new(),
            host_staged: false,
            known_payload_budget: None,
            object_marker_paged: None,
            selectable_output_source: None,
        })
    }

    /// Creates a bounded session whose typed result is an asynchronous storage-buffer readback.
    ///
    /// This is a single-output session: it accepts one texture upload per submission and returns
    /// one [`BufferReadback`]. The graph is encoded, dispatched, copied to staging, and submitted
    /// once per call to [`Self::submit_buffer`]. Range validation follows
    /// [`Self::preflight_buffer_output`] and runs before backend creation.
    pub fn new_buffer_output(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: BufferId,
        range: BufferRange,
        capacity: usize,
    ) -> Result<Self, ProcessingSessionError> {
        Self::new_buffer_session(graph, input, output, range, capacity, None, None)
    }

    pub(crate) fn new_buffer_output_with_backend(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: BufferId,
        range: BufferRange,
        capacity: usize,
        backend: WgpuBackend,
    ) -> Result<Self, ProcessingSessionError> {
        Self::new_buffer_session(graph, input, output, range, capacity, None, Some(backend))
    }

    fn new_buffer_session(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: BufferId,
        range: BufferRange,
        capacity: usize,
        stream: Option<BufferStreamOptions>,
        backend: Option<WgpuBackend>,
    ) -> Result<Self, ProcessingSessionError> {
        let (page_bytes, budget) = match stream {
            Some(options) => {
                Self::validate_readback_alignment(BufferRange::new(0, options.page_bytes))?;
                (Some(options.page_bytes), options.budget)
            }
            None => (None, None),
        };
        let outputs = GraphOutputs::try_new(vec![
            OutputBinding::new("output", OutputResource::Buffer(output)).with_buffer_range(range),
        ])
        .expect("single output binding has a valid name");
        let mut session = Self::new_outputs_internal(
            graph, input, outputs, capacity, budget, page_bytes, backend,
        )?;
        let descriptor = session
            .compiled_plan
            .plan
            .buffers()
            .iter()
            .find(|resource| resource.id == output)
            .expect("validated buffer output")
            .desc;
        session.buffer_output = Some(BufferOutputSelection {
            buffer: output,
            descriptor,
            range,
        });
        Ok(session)
    }

    /// Creates a bounded graph session that reads a selected storage-buffer range in pages.
    ///
    /// The graph runs once per submitted frame. Each call to [`Self::poll_buffer_page`] returns
    /// at most one range, and the next range is not scheduled until the returned page is dropped.
    /// `page_bytes` must be nonzero and aligned to the backend's four-byte copy requirement.
    pub fn new_buffer_output_stream(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: BufferId,
        range: BufferRange,
        page_bytes: u64,
        capacity: usize,
    ) -> Result<Self, ProcessingSessionError> {
        Self::new_buffer_session(
            graph,
            input,
            output,
            range,
            capacity,
            Some(BufferStreamOptions {
                page_bytes,
                budget: None,
            }),
            None,
        )
    }

    pub(crate) fn new_buffer_output_stream_with_backend(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: BufferId,
        range: BufferRange,
        page_bytes: u64,
        capacity: usize,
        backend: WgpuBackend,
    ) -> Result<Self, ProcessingSessionError> {
        Self::new_buffer_session(
            graph,
            input,
            output,
            range,
            capacity,
            Some(BufferStreamOptions {
                page_bytes,
                budget: None,
            }),
            Some(backend),
        )
    }

    /// Creates a paged buffer-output session after known payload preflight and before backend
    /// creation. The budget reserves one page per in-flight slot rather than the entire range.
    pub fn new_buffer_output_stream_with_known_payload_budget(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: BufferId,
        range: BufferRange,
        page_bytes: u64,
        capacity: usize,
        budget: KnownPayloadBudget,
    ) -> Result<Self, ProcessingSessionError> {
        Self::new_buffer_session(
            graph,
            input,
            output,
            range,
            capacity,
            Some(BufferStreamOptions {
                page_bytes,
                budget: Some(budget),
            }),
            None,
        )
    }

    /// Creates a bounded temporal graph session with GPU-resident history.
    pub fn new_temporal(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: fluxen_gpu::TextureId,
        capacity: usize,
        frame_duration: Option<f64>,
        timestamp_tolerance: f64,
        requirements: TemporalRequirements,
    ) -> Result<Self, ProcessingSessionError> {
        Self::new_temporal_internal(
            graph,
            input,
            output,
            TemporalSessionOptions {
                capacity,
                frame_duration,
                timestamp_tolerance,
                requirements,
            },
            None,
        )
    }

    /// Creates a temporal session after checking known payload limits before backend or history
    /// allocation.
    pub fn new_temporal_with_known_payload_budget(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: fluxen_gpu::TextureId,
        options: TemporalSessionOptions,
        budget: KnownPayloadBudget,
    ) -> Result<Self, ProcessingSessionError> {
        Self::new_temporal_internal(graph, input, output, options, Some(budget))
    }

    fn new_temporal_internal(
        graph: RenderGraph,
        input: fluxen_gpu::TextureId,
        output: fluxen_gpu::TextureId,
        options: TemporalSessionOptions,
        budget: Option<KnownPayloadBudget>,
    ) -> Result<Self, ProcessingSessionError> {
        Self::validate_temporal_options(options.capacity, options.requirements)?;
        let (compiled_plan, _) = Self::compile_plan(graph, input, output, true)?;
        let history_texture = compiled_plan
            .plan
            .history_textures()
            .first()
            .copied()
            .ok_or(ProcessingSessionError::TemporalConfiguration {
                reason: TemporalConfigurationError::HistoryCountMustBeOne,
            })?;
        let history_desc = compiled_plan
            .plan
            .textures()
            .iter()
            .find(|resource| resource.id == history_texture)
            .expect("validated history texture")
            .desc;
        if let Some(budget) = budget {
            let estimate = compiled_plan
                .plan
                .known_execution_payload_estimate(&[output])
                .map_err(ProcessingSessionError::PayloadEstimate)?;
            let per_frame_plan = estimate
                .total_bytes
                .checked_sub(estimate.history_texture_bytes)
                .ok_or(ProcessingSessionError::PayloadEstimate(
                    fluxen_gpu::KnownPayloadEstimateError::TotalOverflow,
                ))?;
            let history_bytes = u64::try_from(history_desc.byte_size().ok_or(
                ProcessingSessionError::PayloadEstimate(
                    fluxen_gpu::KnownPayloadEstimateError::TextureSizeOverflow,
                ),
            )?)
            .map_err(|_| {
                ProcessingSessionError::PayloadEstimate(
                    fluxen_gpu::KnownPayloadEstimateError::TextureSizeOverflow,
                )
            })?;
            let active_gpu = Self::checked_payload_add(
                Self::checked_budget_capacity(per_frame_plan, options.capacity)?,
                history_bytes,
            )?;
            let mut staging_per_frame =
                Self::texture_readback_staging_bytes(compiled_plan.output_desc)?;
            let mut host_output_per_frame =
                u64::try_from(compiled_plan.output_desc.byte_size().ok_or(
                    ProcessingSessionError::PayloadEstimate(
                        fluxen_gpu::KnownPayloadEstimateError::TextureSizeOverflow,
                    ),
                )?)
                .map_err(|_| {
                    ProcessingSessionError::PayloadEstimate(
                        fluxen_gpu::KnownPayloadEstimateError::TextureSizeOverflow,
                    )
                })?;
            if !compiled_plan.plan.runtime_repeat_regions().is_empty() {
                staging_per_frame = staging_per_frame.max(4);
                host_output_per_frame = host_output_per_frame.max(4);
            }
            let transfer_staging =
                Self::checked_budget_capacity(staging_per_frame, options.capacity)?;
            let current_upload = Self::plan_upload_capacity(&compiled_plan.plan)?;
            let host_owned = Self::checked_payload_add(
                current_upload,
                Self::checked_budget_capacity(host_output_per_frame, options.capacity)?,
            )?;
            Self::validate_known_payload_budget(
                budget,
                active_gpu,
                transfer_staging,
                current_upload,
                host_owned,
            )?;
        }
        let mut backend = WgpuBackend::new()?.with_max_in_flight(options.capacity)?;
        if let Some(budget) = budget {
            backend.set_idle_pool_budget_bytes(Some(budget.max_idle_backend_pool_payload_bytes));
        }
        let temporal = GpuTemporalSession::new(
            &backend,
            history_desc,
            1,
            options.frame_duration,
            options.timestamp_tolerance,
            options.requirements,
        )?;
        Ok(Self {
            runtime: SessionRuntime::Local(Executor::new(backend)),
            compiled_plan,
            pending: VecDeque::new(),
            pending_output_batches: VecDeque::new(),
            input_pool: Vec::new(),
            dynamic_inputs: Vec::new(),
            capacity: options.capacity,
            temporal: Some(TemporalRuntime {
                session: temporal,
                history_texture,
            }),
            buffer_output: None,
            buffer_output_stream: None,
            output_bindings: GraphOutputs::try_new(vec![OutputBinding::new(
                "output",
                OutputResource::Texture(output),
            )])
            .expect("single output binding has a valid name"),
            output_ranges: vec![None],
            output_readback_regions: HashMap::new(),
            host_staged: false,
            known_payload_budget: budget,
            object_marker_paged: None,
            selectable_output_source: None,
        })
    }

    /// Returns the maximum number of submissions that may be in flight.
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Sets the wgpu idle-resource-pool payload budget for this session's backend.
    ///
    /// This limits known bytes retained after completed work. Active frame resources, pending
    /// submissions, host input/output storage, and driver-private overhead remain outside the cap.
    /// When a [`KnownPayloadBudget`] is attached, this setting can only tighten its idle-pool
    /// limit; requesting a larger or unlimited pool retains the configured maximum.
    pub fn set_idle_pool_budget_bytes(
        &mut self,
        budget_bytes: Option<u64>,
    ) -> Result<(), ProcessingSessionError> {
        let budget_bytes = self.known_payload_budget.map_or(budget_bytes, |budget| {
            Some(
                budget_bytes.map_or(budget.max_idle_backend_pool_payload_bytes, |requested| {
                    requested.min(budget.max_idle_backend_pool_payload_bytes)
                }),
            )
        });
        self.runtime
            .executor_mut()?
            .backend_mut()
            .set_idle_pool_budget_bytes(budget_bytes);
        Ok(())
    }

    /// Returns the known payload currently retained by this session's idle wgpu resource pools.
    pub fn known_idle_pool_payload_bytes(&self) -> u64 {
        let Ok(executor) = self.runtime.executor() else {
            return 0;
        };
        let child_pool_bytes =
            self.object_marker_paged
                .as_ref()
                .map_or(0, |pipeline| match &pipeline.phase {
                    ObjectMarkerPagedPhase::Watershed { pager, .. } => {
                        pager.known_idle_pool_payload_bytes()
                    }
                    ObjectMarkerPagedPhase::Contours { session, .. } => session
                        .runtime
                        .executor()
                        .expect("contours use a local executor")
                        .backend()
                        .known_idle_pool_payload_bytes(),
                    ObjectMarkerPagedPhase::Ready | ObjectMarkerPagedPhase::Upstream => 0,
                });
        executor
            .backend()
            .known_idle_pool_payload_bytes()
            .saturating_add(child_pool_bytes)
    }

    /// Reports graph, upload-vector, readback, temporal-history, and idle-pool payload currently
    /// known to the session.
    ///
    /// The plan term reserves each configured in-flight slot using its selected output bindings.
    /// Host uploads and materialized outputs use observable `Vec::capacity`; pending readback
    /// staging uses the backend ticket's exact buffer size. Explicit host-staged execution,
    /// paged Object Marker child phases, queue/driver-private upload staging, and allocator slack
    /// remain outside this partial report. The paged Object Marker mode returns a typed unsupported
    /// result until its cross-phase ledger is available.
    pub fn known_payload_estimate(
        &self,
    ) -> Result<KnownSessionPayloadEstimate, ProcessingSessionError> {
        self.require_standard_executor()?;
        if self.host_staged {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::ExternalExecution,
            });
        }
        if self.object_marker_paged.is_some() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::PagedObjectMarker,
            });
        }
        let pinned_textures = self
            .output_bindings
            .bindings()
            .iter()
            .filter_map(|binding| match binding.resource {
                OutputResource::Texture(texture) => Some(texture),
                OutputResource::Buffer(_)
                | OutputResource::Tensor(_)
                | OutputResource::External(_) => None,
            })
            .collect::<Vec<_>>();
        let estimate = self
            .compiled_plan
            .plan
            .known_execution_payload_estimate(&pinned_textures)
            .map_err(ProcessingSessionError::PayloadEstimate)?;
        let per_frame_plan_bytes = estimate
            .total_bytes
            .checked_sub(estimate.history_texture_bytes)
            .ok_or(ProcessingSessionError::PayloadEstimate(
                fluxen_gpu::KnownPayloadEstimateError::TotalOverflow,
            ))?;
        let capacity = u64::try_from(self.capacity).map_err(|_| {
            ProcessingSessionError::PayloadEstimate(
                fluxen_gpu::KnownPayloadEstimateError::TotalOverflow,
            )
        })?;
        let in_flight_plan_bytes = per_frame_plan_bytes.checked_mul(capacity).ok_or(
            ProcessingSessionError::PayloadEstimate(
                fluxen_gpu::KnownPayloadEstimateError::TotalOverflow,
            ),
        )?;
        let temporal_history_bytes = if let Some(temporal) = &self.temporal {
            let history = temporal.session.history();
            let per_history_texture = u64::try_from(history.descriptor().byte_size().ok_or(
                ProcessingSessionError::PayloadEstimate(
                    fluxen_gpu::KnownPayloadEstimateError::TextureSizeOverflow,
                ),
            )?)
            .map_err(|_| {
                ProcessingSessionError::PayloadEstimate(
                    fluxen_gpu::KnownPayloadEstimateError::TextureSizeOverflow,
                )
            })?;
            per_history_texture
                .checked_mul(u64::try_from(history.capacity()).map_err(|_| {
                    ProcessingSessionError::PayloadEstimate(
                        fluxen_gpu::KnownPayloadEstimateError::TotalOverflow,
                    )
                })?)
                .ok_or(ProcessingSessionError::PayloadEstimate(
                    fluxen_gpu::KnownPayloadEstimateError::TotalOverflow,
                ))?
        } else {
            0
        };
        let retained_upload_capacity_bytes = self.retained_upload_capacity()?;
        let active_readback_staging_bytes = self.known_pending_readback_staging_bytes()?;
        let retained_host_output_capacity_bytes =
            self.known_retained_host_output_capacity_bytes()?;
        let idle_pool_bytes = self
            .runtime
            .executor()?
            .backend()
            .known_idle_pool_payload_bytes();
        let total_bytes = Self::checked_payload_add(
            Self::checked_payload_add(
                Self::checked_payload_add(
                    Self::checked_payload_add(
                        Self::checked_payload_add(in_flight_plan_bytes, temporal_history_bytes)?,
                        retained_upload_capacity_bytes,
                    )?,
                    active_readback_staging_bytes,
                )?,
                retained_host_output_capacity_bytes,
            )?,
            idle_pool_bytes,
        )?;
        Ok(KnownSessionPayloadEstimate {
            in_flight_plan_bytes,
            temporal_history_bytes,
            retained_upload_capacity_bytes,
            active_readback_staging_bytes,
            retained_host_output_capacity_bytes,
            idle_pool_bytes,
            total_bytes,
        })
    }

    /// Attaches category-specific known-payload limits before subsequent frame submissions.
    ///
    /// Active GPU resources use a checked plan descriptor reservation across capacity. Transfer
    /// and host output budgets reserve the worst output phase per slot, including padded texture
    /// readbacks and sequential runtime-status phases. Upload Vec capacity is checked again before
    /// replacing the graph input. Idle backend pools receive the corresponding byte cap. The
    /// limits exclude opaque queue/driver staging and native allocation overhead.
    pub fn with_known_payload_budget(
        mut self,
        budget: KnownPayloadBudget,
    ) -> Result<Self, ProcessingSessionError> {
        self.require_standard_executor()?;
        if self.host_staged {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::ExternalExecution,
            });
        }
        let (active_gpu, transfer_staging, current_upload, host_owned) =
            self.known_budget_requirements()?;
        if active_gpu > budget.max_active_gpu_payload_bytes {
            return Err(Self::budget_error(
                KnownPayloadBudgetCategory::ActiveGpu,
                0,
                active_gpu,
                budget.max_active_gpu_payload_bytes,
            ));
        }
        if transfer_staging > budget.max_transfer_staging_bytes {
            return Err(Self::budget_error(
                KnownPayloadBudgetCategory::TransferStaging,
                0,
                transfer_staging,
                budget.max_transfer_staging_bytes,
            ));
        }
        if host_owned > budget.max_host_owned_payload_bytes {
            let output_reservation = host_owned.checked_sub(current_upload).ok_or(
                ProcessingSessionError::PayloadEstimate(
                    fluxen_gpu::KnownPayloadEstimateError::TotalOverflow,
                ),
            )?;
            return Err(Self::budget_error(
                KnownPayloadBudgetCategory::HostOwned,
                current_upload,
                output_reservation,
                budget.max_host_owned_payload_bytes,
            ));
        }
        self.runtime
            .executor_mut()?
            .backend_mut()
            .set_idle_pool_budget_bytes(Some(budget.max_idle_backend_pool_payload_bytes));
        self.known_payload_budget = Some(budget);
        Ok(self)
    }

    /// Returns the number of frames occupying session capacity.
    ///
    /// For paged buffer streams, unread terminal events continue to occupy capacity until polled.
    /// An out-of-core worker occupies one slot until its terminal result or error is consumed.
    pub fn pending_len(&self) -> usize {
        if let SessionRuntime::OutOfCore(worker) = &self.runtime {
            return usize::from(worker.is_pending());
        }
        let pipeline_pending = self
            .object_marker_paged
            .as_ref()
            .is_some_and(|pipeline| !matches!(&pipeline.phase, ObjectMarkerPagedPhase::Ready));
        if let Some(stream) = &self.buffer_output_stream {
            (self.pending_output_batches.len() + stream.terminal_events.len())
                .max(usize::from(pipeline_pending))
        } else {
            (self.pending.len() + self.pending_output_batches.len())
                .max(usize::from(pipeline_pending))
        }
    }

    #[cfg(all(test, feature = "internal-candidate-tests"))]
    pub(crate) fn set_front_runtime_repeat_budget_for_test(&mut self, maximum_repeats: u64) {
        let pending = self
            .pending_output_batches
            .front_mut()
            .expect("test repeat limit requires a submitted output batch");
        assert!(
            pending.runtime_region_index.is_some(),
            "test repeat limit requires an active runtime region"
        );
        pending.runtime_repeats_remaining = maximum_repeats;
    }

    #[cfg(feature = "internal-candidate-tests")]
    pub(crate) fn inject_next_output_readback_failure_for_test(&mut self) {
        self.pending_output_batches
            .front_mut()
            .expect("test readback failure requires a submitted output batch")
            .fail_next_readback_for_test = true;
    }

    #[cfg(all(test, feature = "internal-candidate-tests"))]
    fn set_object_marker_paged_generation_limit_for_test(&mut self, generation_limit: u32) {
        self.object_marker_paged
            .as_mut()
            .expect("test generation limit requires paged Object Marker mode")
            .watershed_generation_limit_for_test = Some(generation_limit);
    }

    #[cfg(all(test, feature = "internal-candidate-tests"))]
    fn inject_next_object_marker_paged_readback_failure_for_test(&mut self) {
        self.object_marker_paged
            .as_mut()
            .expect("test readback failure requires paged Object Marker mode")
            .inject_page_readback_failure_for_test = true;
    }

    /// Requests cancellation of the active paged Object Marker frame.
    ///
    /// Any submitted upstream or contour work is retired before the next poll returns the typed
    /// cancellation error. No intermediate or partial labels are published.
    pub fn cancel_object_marker_paged(&mut self) -> Result<(), ProcessingSessionError> {
        let Some(pipeline) = self.object_marker_paged.as_mut() else {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::PagedObjectMarker,
            });
        };
        pipeline.cancellation.cancel();
        Ok(())
    }

    /// Returns the current phase when this is a paged Object Marker session.
    pub fn object_marker_paged_progress(&self) -> Option<ObjectMarkerPagedProgress> {
        let pipeline = self.object_marker_paged.as_ref()?;
        Some(match &pipeline.phase {
            ObjectMarkerPagedPhase::Ready => ObjectMarkerPagedProgress::Ready,
            ObjectMarkerPagedPhase::Upstream => ObjectMarkerPagedProgress::Upstream,
            ObjectMarkerPagedPhase::Watershed { pager, .. } if pager.has_pending_page() => {
                ObjectMarkerPagedProgress::WatershedPageInFlight
            }
            ObjectMarkerPagedPhase::Watershed { .. } => ObjectMarkerPagedProgress::Watershed,
            ObjectMarkerPagedPhase::Contours { .. } => ObjectMarkerPagedProgress::Contours,
        })
    }

    /// Returns the selected buffer output contract for a buffer-output session.
    pub fn buffer_output(&self) -> Option<(BufferId, BufferDesc, BufferRange)> {
        self.buffer_output
            .map(|selection| (selection.buffer, selection.descriptor, selection.range))
    }

    /// Returns the logical texture selected for readback.
    pub const fn output_texture(&self) -> fluxen_gpu::TextureId {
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
                    let request = OutputReadbackRequest::Texture {
                        texture,
                        width: descriptor.extent.width,
                        height: descriptor.extent.height,
                    };
                    Ok(self
                        .output_readback_regions
                        .get(&binding.name)
                        .copied()
                        .map(|region| OutputReadbackRequest::TextureRegion {
                            texture,
                            width: descriptor.extent.width,
                            height: descriptor.extent.height,
                            region,
                        })
                        .unwrap_or(request))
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
        plan: &fluxen_gpu::RenderPlan,
        output_readback_regions: &HashMap<String, Roi>,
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
                            region: None,
                            binding,
                            descriptor,
                            ticket: OutputReadbackTicket::Texture(ticket),
                        })
                    }
                    (
                        OutputResource::Texture(texture),
                        OutputReadbackTicket::TextureRegion(ticket),
                    ) => {
                        let descriptor = plan
                            .textures()
                            .iter()
                            .find(|resource| resource.id == texture)
                            .ok_or(GraphError::UnknownTexture { texture })?
                            .desc;
                        let region = output_readback_regions.get(&binding.name).copied().ok_or(
                            ProcessingSessionError::UnsupportedCapability {
                                capability: SessionCapability::MultiOutput,
                            },
                        )?;
                        Ok(PendingOutputReadback::Texture {
                            binding,
                            descriptor,
                            region: Some(region),
                            ticket: OutputReadbackTicket::TextureRegion(ticket),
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
        self.submit_outputs_with_parameters(descriptor, pixels, GraphParameterSnapshot::empty())
    }

    /// Starts one frame execution with an immutable graph-parameter snapshot for this submission.
    ///
    /// Every update is validated before the input upload is replaced or GPU work is queued. The
    /// graph plan remains unchanged; parameter values are copied into the per-frame backend
    /// uniform storage while commands are encoded.
    pub fn submit_outputs_with_parameters(
        &mut self,
        descriptor: FrameDesc,
        pixels: Vec<u8>,
        parameters: GraphParameterSnapshot,
    ) -> Result<(), ProcessingSessionError> {
        self.require_single_input()?;
        let input_bytes = Self::checked_capacity_bytes(pixels.len())?;
        self.submit_output_batch(descriptor, pixels, parameters, input_bytes)
    }

    fn submit_output_batch(
        &mut self,
        descriptor: FrameDesc,
        pixels: Vec<u8>,
        parameters: GraphParameterSnapshot,
        input_bytes: u64,
    ) -> Result<(), ProcessingSessionError> {
        self.require_standard_executor()?;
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
        if self.pending_len() >= self.capacity {
            return Err(ProcessingSessionError::QueueFull {
                capacity: self.capacity,
            });
        }
        if !parameters.is_empty()
            && (self.temporal.is_some()
                || self.buffer_output.is_some()
                || self.buffer_output_stream.is_some()
                || self.object_marker_paged.is_some()
                || !self.compiled_plan.plan.runtime_repeat_regions().is_empty()
                || self
                    .output_bindings
                    .bindings()
                    .iter()
                    .any(|binding| !matches!(binding.resource, OutputResource::Texture(_))))
        {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::DynamicParameters,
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
        self.compiled_plan
            .plan
            .validate_parameter_snapshot(&parameters)?;
        if self.object_marker_paged.is_some() {
            let input_capacity = Self::checked_capacity_bytes(pixels.capacity())?;
            let budget = self
                .known_payload_budget
                .expect("paged Object Marker sessions always carry their constructor budget");
            let current_upload = self.retained_upload_capacity()?;
            let current_input_upload = self
                .compiled_plan
                .plan
                .passes()
                .iter()
                .find_map(|pass| match pass {
                    Pass::Upload { texture, data } if *texture == self.compiled_plan.input => {
                        Some(data.capacity())
                    }
                    Pass::Upload { .. }
                    | Pass::CopyTexture { .. }
                    | Pass::BufferUpload { .. }
                    | Pass::Compute(_)
                    | Pass::MixedCompute(_)
                    | Pass::BufferCompute(_)
                    | Pass::IndirectBufferCompute(_)
                    | Pass::ExternalInference(_) => None,
                })
                .ok_or(GraphError::MissingUpload {
                    texture: self.compiled_plan.input,
                })
                .map_err(ProcessingSessionError::from)?;
            let projected_upload = if self.input_pool.len() < self.capacity {
                Self::checked_payload_add(current_upload, input_capacity)?
            } else {
                current_upload
                    .checked_sub(Self::checked_capacity_bytes(current_input_upload)?)
                    .and_then(|bytes| bytes.checked_add(input_capacity))
                    .ok_or(ProcessingSessionError::PayloadEstimate(
                        fluxen_gpu::KnownPayloadEstimateError::TotalOverflow,
                    ))?
            };
            let (_, host_output) = self.known_output_reservations_per_frame()?;
            let current_host = Self::checked_payload_add(current_upload, host_output)?;
            let projected_host = Self::checked_payload_add(projected_upload, host_output)?;
            if projected_host > budget.max_host_owned_payload_bytes {
                return Err(ProcessingSessionError::KnownPayloadBudgetExceeded {
                    category: KnownPayloadBudgetCategory::HostOwned,
                    current_bytes: current_host,
                    requested_bytes: projected_host.saturating_sub(current_host),
                    maximum_bytes: budget.max_host_owned_payload_bytes,
                });
            }
        } else {
            self.check_known_payload_budget_for_input(pixels.capacity(), false)?;
        }
        let previous_pixels = self
            .compiled_plan
            .plan
            .replace_upload(self.compiled_plan.input, pixels)?;
        self.recycle_input_buffer(previous_pixels);

        let runtime_region_index =
            (!self.compiled_plan.plan.runtime_repeat_regions().is_empty()).then_some(0);
        let mut requests = Vec::with_capacity(self.output_bindings.bindings().len());
        if self.buffer_output_stream.is_none() {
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
                        requests.push(
                            self.output_readback_regions
                                .get(&binding.name)
                                .copied()
                                .map(|region| OutputReadbackRequest::TextureRegion {
                                    texture,
                                    width: descriptor.extent.width,
                                    height: descriptor.extent.height,
                                    region,
                                })
                                .unwrap_or(OutputReadbackRequest::Texture {
                                    texture,
                                    width: descriptor.extent.width,
                                    height: descriptor.extent.height,
                                }),
                        );
                    }
                    OutputResource::Buffer(buffer) => {
                        requests.push(OutputReadbackRequest::Buffer {
                            buffer,
                            range: range.expect("validated buffer output range").offset
                                ..range.expect("validated buffer output range").offset
                                    + range.expect("validated buffer output range").size,
                        })
                    }
                    OutputResource::Tensor(_) | OutputResource::External(_) => {
                        return Err(ProcessingSessionError::UnsupportedCapability {
                            capability: SessionCapability::Tensors,
                        });
                    }
                }
            }
        }
        let (submission, tickets, status_only) = if let Some(index) = runtime_region_index {
            let pinned_readback_textures = requests
                .iter()
                .filter_map(|request| match request {
                    OutputReadbackRequest::Texture { texture, .. } => Some(*texture),
                    OutputReadbackRequest::TextureRegion { texture, .. } => Some(*texture),
                    OutputReadbackRequest::Buffer { .. } => None,
                })
                .collect::<Vec<_>>();
            let (submission, ticket) = self
                .runtime
                .executor_mut()?
                .backend_mut()
                .execute_runtime_repeat_initial_segment(
                    &descriptor,
                    &self.compiled_plan.plan,
                    index,
                    &pinned_readback_textures,
                )?;
            (submission, vec![ticket], true)
        } else if self.buffer_output_stream.is_some() {
            let submission = self
                .runtime
                .executor_mut()?
                .backend_mut()
                .execute_for_buffer_output_stream(&descriptor, &self.compiled_plan.plan)?;
            (submission, Vec::new(), false)
        } else {
            let backend = self.runtime.executor_mut()?.backend_mut();
            let (submission, tickets) = if parameters.is_empty() {
                backend.execute_with_output_readbacks(
                    &descriptor,
                    &self.compiled_plan.plan,
                    &requests,
                )?
            } else {
                backend.execute_with_output_readbacks_and_parameters(
                    &descriptor,
                    &self.compiled_plan.plan,
                    &requests,
                    parameters,
                )?
            };
            (submission, tickets, false)
        };
        let mut readbacks = Vec::with_capacity(tickets.len());
        let mut output_bytes = 0u64;
        for (index, ticket) in tickets.into_iter().enumerate() {
            if status_only {
                if index != 0 {
                    return Err(ProcessingSessionError::UnsupportedCapability {
                        capability: SessionCapability::Buffers,
                    });
                }
                output_bytes = output_bytes.saturating_add(4);
                readbacks.push(PendingOutputReadback::RuntimeStatus {
                    ticket: match ticket {
                        OutputReadbackTicket::Buffer(ticket) => {
                            OutputReadbackTicket::Buffer(ticket)
                        }
                        OutputReadbackTicket::Texture(_)
                        | OutputReadbackTicket::TextureRegion(_) => {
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
                        region: None,
                        ticket: OutputReadbackTicket::Texture(ticket),
                    });
                }
                (OutputResource::Texture(texture), OutputReadbackTicket::TextureRegion(ticket)) => {
                    let texture_descriptor = self
                        .compiled_plan
                        .plan
                        .textures()
                        .iter()
                        .find(|resource| resource.id == *texture)
                        .expect("validated output texture")
                        .desc;
                    let region = self
                        .output_readback_regions
                        .get(&binding.name)
                        .copied()
                        .expect("regional ticket has a configured source region");
                    output_bytes = output_bytes.saturating_add(
                        u64::from(region.width)
                            .saturating_mul(u64::from(region.height))
                            .saturating_mul(texture_descriptor.format.bytes_per_texel() as u64),
                    );
                    readbacks.push(PendingOutputReadback::Texture {
                        binding: binding.clone(),
                        descriptor: texture_descriptor,
                        region: Some(region),
                        ticket: OutputReadbackTicket::TextureRegion(ticket),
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
        report.host_input_bytes = ReportValue::Available(input_bytes);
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
            runtime_slot_leased: runtime_region_index.is_some()
                || self.buffer_output_stream.is_some(),
            buffer_stream_cursor: 0,
            buffer_stream_page_count: 0,
            buffer_stream_continuation_submissions: 0,
            buffer_stream_readback_submissions: 0,
            buffer_stream_cancel_requested: false,
            #[cfg(feature = "internal-candidate-tests")]
            fail_next_readback_for_test: false,
        });
        if let Some(pipeline) = self.object_marker_paged.as_mut() {
            pipeline.phase = ObjectMarkerPagedPhase::Upstream;
            pipeline.cancellation = CancellationToken::new();
        }
        Ok(())
    }

    /// Polls the oldest unified output batch.
    ///
    /// This returns immediately while readbacks are pending. Runtime repeat regions advance one
    /// bounded GPU submission per poll and never wait synchronously for convergence.
    pub fn poll_outputs_completed(
        &mut self,
    ) -> Result<Option<GraphOutputBatch>, ProcessingSessionError> {
        self.require_standard_executor()?;
        if self.buffer_output_stream.is_some() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::BufferReadback,
            });
        }
        if self.object_marker_paged.is_some() {
            return self.poll_object_marker_paged();
        }
        self.poll_outputs_completed_inner()
    }

    fn poll_object_marker_paged(
        &mut self,
    ) -> Result<Option<GraphOutputBatch>, ProcessingSessionError> {
        let Some(mut pipeline) = self.object_marker_paged.take() else {
            return self.poll_outputs_completed_inner();
        };
        let result = self.advance_object_marker_paged(&mut pipeline);
        if result.is_err() {
            pipeline.phase = ObjectMarkerPagedPhase::Ready;
            pipeline.cancellation = CancellationToken::new();
        }
        self.object_marker_paged = Some(pipeline);
        result
    }

    fn advance_object_marker_paged(
        &mut self,
        pipeline: &mut ObjectMarkerPagedPipeline,
    ) -> Result<Option<GraphOutputBatch>, ProcessingSessionError> {
        let phase = std::mem::replace(&mut pipeline.phase, ObjectMarkerPagedPhase::Ready);
        match phase {
            ObjectMarkerPagedPhase::Ready => Ok(None),
            ObjectMarkerPagedPhase::Upstream => {
                let Some(batch) = self.poll_outputs_completed_inner()? else {
                    pipeline.phase = ObjectMarkerPagedPhase::Upstream;
                    return Ok(None);
                };
                if pipeline.cancellation.is_cancelled() {
                    pipeline.cancellation = CancellationToken::new();
                    return Err(ObjectWatershedPagedSessionError::Cancelled.into());
                }
                let descriptor = batch.descriptor;
                let mut foreground = None;
                let mut components = None;
                let mut markers = None;
                for output in batch.outputs {
                    match (output.name.as_str(), output.value) {
                        ("foreground", GraphOutputValue::Texture { pixels, .. }) => {
                            foreground = Some(pixels)
                        }
                        ("components_and_status", GraphOutputValue::Buffer(buffer)) => {
                            components = Some(buffer.into_u32s()?)
                        }
                        ("markers_and_status", GraphOutputValue::Buffer(buffer)) => {
                            markers = Some(buffer.into_u32s()?)
                        }
                        _ => {
                            return Err(ProcessingSessionError::UnsupportedCapability {
                                capability: SessionCapability::MultiOutput,
                            });
                        }
                    }
                }
                let foreground =
                    foreground.ok_or(ProcessingSessionError::UnsupportedCapability {
                        capability: SessionCapability::MultiOutput,
                    })?;
                let components =
                    components.ok_or(ProcessingSessionError::UnsupportedCapability {
                        capability: SessionCapability::Buffers,
                    })?;
                let markers = markers.ok_or(ProcessingSessionError::UnsupportedCapability {
                    capability: SessionCapability::Buffers,
                })?;
                let extent = pipeline.output.extent;
                let generation_limit =
                    u32::try_from(u64::from(extent.width) * u64::from(extent.height))
                        .map_err(|_| ProcessingSessionError::ObjectMarkerPagedInvalidContract)?;
                #[cfg(all(test, feature = "internal-candidate-tests"))]
                let generation_limit = pipeline
                    .watershed_generation_limit_for_test
                    .unwrap_or(generation_limit);
                let pager = ObjectWatershedPagedSession::new_from_upstream_readbacks_with_scratch(
                    extent.width,
                    extent.height,
                    &foreground,
                    &components,
                    &markers,
                    PagedWatershedOptions {
                        generation_limit,
                        maximum_host_payload_bytes: pipeline.options.maximum_host_payload_bytes,
                        scratch_directory: &pipeline.options.scratch_directory,
                        maximum_scratch_payload_bytes: pipeline
                            .options
                            .maximum_scratch_payload_bytes,
                        scratch_io_counts: None,
                    },
                )?;
                #[cfg(all(test, feature = "internal-candidate-tests"))]
                let mut pager = pager;
                #[cfg(all(test, feature = "internal-candidate-tests"))]
                if pipeline.inject_page_readback_failure_for_test {
                    pager.inject_next_page_readback_failure_for_test();
                    pipeline.inject_page_readback_failure_for_test = false;
                }
                pipeline.phase = ObjectMarkerPagedPhase::Watershed {
                    descriptor,
                    pager: Box::new(pager),
                };
                Ok(None)
            }
            ObjectMarkerPagedPhase::Watershed {
                descriptor,
                mut pager,
            } => match pager.poll(&pipeline.cancellation) {
                Ok(None) => {
                    pipeline.phase = ObjectMarkerPagedPhase::Watershed { descriptor, pager };
                    Ok(None)
                }
                Ok(Some(labels)) => {
                    if pipeline.cancellation.is_cancelled() {
                        return Err(ObjectWatershedPagedSessionError::Cancelled.into());
                    }
                    let texture =
                        TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
                    let mut graph = RenderGraph::new();
                    let image = graph.import_texture(texture)?;
                    let session_input = vec![0, 0, 0, 255];
                    graph.add_upload(image, session_input.clone())?;
                    let label_buffer = graph.create_buffer(BufferDesc::new(
                        u64::from(pipeline.output.extent.width)
                            .checked_mul(u64::from(pipeline.output.extent.height))
                            .and_then(|pixels| pixels.checked_add(1))
                            .and_then(|words| words.checked_mul(4))
                            .ok_or(ProcessingSessionError::ObjectMarkerPagedInvalidContract)?,
                        BufferUsage::STORAGE | BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
                    ))?;
                    let pixel_count = u64::from(pipeline.output.extent.width)
                        * u64::from(pipeline.output.extent.height);
                    let label_output_bytes = pixel_count
                        .checked_add(1)
                        .and_then(|words| words.checked_mul(4))
                        .ok_or(ProcessingSessionError::ObjectMarkerPagedInvalidContract)?;
                    let (label_upload_bytes, compact_active_slots) = {
                        let force_fixed_contours = cfg!(feature = "internal-candidate-tests")
                            && std::env::var(
                                "MOTIONFORGE_OBJECT_MARKER_PAGED_FORCE_FIXED_CONTOURS",
                            )
                            .as_deref()
                                == Ok("1");
                        if !force_fixed_contours
                            && pixel_count >= 2_073_600
                            && pipeline.output.contours.is_some()
                            && should_collect_sparse_edge_slots(
                                pipeline.output.extent.width,
                                pipeline.output.extent.height,
                                &labels,
                            )
                        {
                            let maximum_active_edges =
                                usize::try_from((pixel_count / 1_000).max(1)).map_err(|_| {
                                    ProcessingSessionError::ObjectMarkerPagedInvalidContract
                                })?;
                            let (bytes, active_slots) =
                                serialize_object_labels_and_collect_edge_slots(
                                    pipeline.output.extent.width,
                                    pipeline.output.extent.height,
                                    &labels,
                                    maximum_active_edges,
                                )
                                .ok_or(ProcessingSessionError::ObjectMarkerPagedInvalidContract)?;
                            (bytes, active_slots)
                        } else {
                            let mut labels_with_status = labels.clone();
                            labels_with_status.push(0);
                            (
                                labels_with_status
                                    .iter()
                                    .flat_map(|label| label.to_ne_bytes())
                                    .collect(),
                                None,
                            )
                        }
                    };
                    graph.add_buffer_upload(label_buffer, label_upload_bytes)?;
                    let contour_output = if let Some(contours) = pipeline.output.contours {
                        let sparse_slots = compact_active_slots.filter(|slots| {
                            slots.len() as u64 <= (pixel_count / 1_000).max(1)
                                && (slots.len() as u64)
                                    .checked_mul(12)
                                    .and_then(|bytes| bytes.checked_add(20))
                                    .is_some_and(|bytes| bytes < contours.byte_len)
                        });
                        let generated = if let Some(slots) = sparse_slots {
                            add_object_label_contour_edges_sparse_slots_to_graph(
                                &mut graph,
                                pipeline.output.extent.width,
                                pipeline.output.extent.height,
                                label_buffer,
                                &slots,
                            )
                        } else {
                            add_object_label_contour_edges_from_labels_to_graph(
                                &mut graph,
                                pipeline.output.extent.width,
                                pipeline.output.extent.height,
                                label_buffer,
                            )
                        }
                        .map_err(ObjectWatershedPagedSessionError::from)?;
                        if generated.width != contours.width
                            || generated.height != contours.height
                            || generated.byte_len > contours.byte_len
                        {
                            return Err(ProcessingSessionError::ObjectMarkerPagedInvalidContract);
                        }
                        Some(generated)
                    } else {
                        None
                    };
                    let mut bindings = vec![
                        OutputBinding::new(
                            "labels_and_status",
                            OutputResource::Buffer(label_buffer),
                        )
                        .with_buffer_range(BufferRange::new(0, label_output_bytes)),
                    ];
                    if let Some(contours) = contour_output {
                        bindings.push(
                            OutputBinding::new("contours", OutputResource::Buffer(contours.buffer))
                                .with_buffer_range(BufferRange::new(0, contours.byte_len)),
                        );
                    }
                    bindings.push(OutputBinding::new(
                        "internal_input",
                        OutputResource::Texture(image),
                    ));
                    let outputs = GraphOutputs::try_new(bindings)
                        .expect("paged Object Marker output names are unique and non-empty");
                    let budget = KnownPayloadBudget {
                        max_active_gpu_payload_bytes: pipeline.options.maximum_gpu_payload_bytes,
                        max_transfer_staging_bytes: pipeline.options.maximum_transfer_staging_bytes,
                        max_host_owned_payload_bytes: pipeline.options.maximum_host_payload_bytes,
                        max_idle_backend_pool_payload_bytes: 0,
                    };
                    let mut session = GraphSession::new_outputs_with_known_payload_budget(
                        graph, image, outputs, 1, budget,
                    )?;
                    session.set_idle_pool_budget_bytes(Some(0))?;
                    let internal_descriptor = FrameDesc {
                        image: texture,
                        ..descriptor
                    };
                    session.submit_outputs(internal_descriptor, session_input)?;
                    pipeline.phase = ObjectMarkerPagedPhase::Contours {
                        session: Box::new(session),
                        descriptor,
                    };
                    Ok(None)
                }
                Err(error) => Err(error.into()),
            },
            ObjectMarkerPagedPhase::Contours {
                mut session,
                descriptor,
            } => match session.poll_outputs_completed()? {
                Some(mut batch) => {
                    if pipeline.cancellation.is_cancelled() {
                        return Err(ObjectWatershedPagedSessionError::Cancelled.into());
                    }
                    batch
                        .outputs
                        .retain(|output| output.name != "internal_input");
                    batch.descriptor = descriptor;
                    pipeline.cancellation = CancellationToken::new();
                    Ok(Some(batch))
                }
                None => {
                    pipeline.phase = ObjectMarkerPagedPhase::Contours {
                        session,
                        descriptor,
                    };
                    Ok(None)
                }
            },
        }
    }

    fn poll_outputs_completed_inner(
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
            match self
                .runtime
                .executor_mut()?
                .poll_submission(&mut front.submission)
            {
                Ok(status) => front.submission_ready = status == SubmissionStatus::Ready,
                Err(error) => {
                    self.discard_front_output_batch(false);
                    return Err(error.into());
                }
            }
        }
        #[cfg(feature = "internal-candidate-tests")]
        if front.fail_next_readback_for_test {
            let submission_completed = front.submission_ready;
            self.discard_front_output_batch(submission_completed);
            return Err(WgpuBackendError::Map("injected output readback failure".into()).into());
        }
        for index in 0..front.readbacks.len() {
            if front.values[index].is_some() {
                continue;
            }
            let result = match &mut front.readbacks[index] {
                PendingOutputReadback::Texture { ticket, .. }
                | PendingOutputReadback::Buffer { ticket, .. }
                | PendingOutputReadback::RuntimeStatus { ticket } => self
                    .runtime
                    .executor_mut()?
                    .backend_mut()
                    .poll_output_readback(ticket),
            };
            let result = match result {
                Ok(result) => result,
                Err(error) => {
                    let submission_completed = front.submission_ready;
                    self.discard_front_output_batch(submission_completed);
                    return Err(error.into());
                }
            };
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
                    OutputReadback::TextureRegion(pixels) => GraphOutputValue::TextureRegion {
                        descriptor: match &front.readbacks[index] {
                            PendingOutputReadback::Texture {
                                descriptor,
                                region: Some(_),
                                ..
                            } => *descriptor,
                            PendingOutputReadback::Texture { .. }
                            | PendingOutputReadback::Buffer { .. }
                            | PendingOutputReadback::RuntimeStatus { .. } => unreachable!(),
                        },
                        region: match &front.readbacks[index] {
                            PendingOutputReadback::Texture {
                                region: Some(region),
                                ..
                            } => *region,
                            PendingOutputReadback::Texture { .. }
                            | PendingOutputReadback::Buffer { .. }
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
        if let Some(stream) = self
            .buffer_output_stream
            .as_mut()
            .filter(|_| front.buffer_stream_cancel_requested)
        {
            let descriptor = front.descriptor;
            let pages_emitted = front.buffer_stream_page_count;
            let bytes_emitted = front.buffer_stream_cursor;
            if front.runtime_slot_leased {
                self.runtime
                    .executor_mut()?
                    .backend_mut()
                    .release_runtime_slot(&front.submission);
                front.runtime_slot_leased = false;
            }
            self.pending_output_batches.pop_front();
            stream
                .terminal_events
                .push_back(BufferOutputStreamEvent::Cancelled {
                    descriptor,
                    pages_emitted,
                    bytes_emitted,
                });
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
                GraphOutputValue::TextureRegion { .. } => {
                    unreachable!("runtime status is a buffer")
                }
            };
            if status > 1 {
                self.runtime
                    .executor_mut()?
                    .backend_mut()
                    .release_runtime_slot(&front.submission);
                self.pending_output_batches.pop_front();
                return Err(ProcessingSessionError::RuntimeAlgorithmStatus { status });
            }
            if status == 1 {
                if front.runtime_repeats_remaining == 0 {
                    self.runtime
                        .executor_mut()?
                        .backend_mut()
                        .release_runtime_slot(&front.submission);
                    self.pending_output_batches.pop_front();
                    return Err(WgpuBackendError::RuntimeRepeatLimitExceeded.into());
                }
                let region = &self.compiled_plan.plan.runtime_repeat_regions()[region_index];
                let chunks = u64::from(region.chunks_per_submission)
                    .min(front.runtime_repeats_remaining) as u32;
                let repeat = self
                    .runtime
                    .executor_mut()?
                    .backend_mut()
                    .submit_runtime_repeat_group(
                        &front.descriptor,
                        &self.compiled_plan.plan,
                        region_index,
                        &front.submission,
                        chunks,
                    );
                let (submission, ticket) = match repeat {
                    Ok(repeat) => repeat,
                    Err(error) => {
                        self.runtime
                            .executor_mut()?
                            .backend_mut()
                            .release_runtime_slot(&front.submission);
                        self.pending_output_batches.pop_front();
                        return Err(error.into());
                    }
                };
                front.runtime_repeats_remaining -= u64::from(chunks);
                if self.buffer_output_stream.is_some() {
                    front.buffer_stream_continuation_submissions = front
                        .buffer_stream_continuation_submissions
                        .saturating_add(1);
                }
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
                let next_region_index = (region_index + 1
                    < self.compiled_plan.plan.runtime_repeat_regions().len())
                .then_some(region_index + 1);
                let requests = if next_region_index.is_some() || self.buffer_output_stream.is_some()
                {
                    &[][..]
                } else {
                    runtime_requests.as_slice()
                };
                let continuation = self
                    .runtime
                    .executor_mut()?
                    .backend_mut()
                    .submit_runtime_repeat_suffix(
                        &front.descriptor,
                        &self.compiled_plan.plan,
                        region_index,
                        next_region_index,
                        &front.submission,
                        requests,
                    );
                let (submission, tickets) = match continuation {
                    Ok(continuation) => continuation,
                    Err(error) => {
                        self.runtime
                            .executor_mut()?
                            .backend_mut()
                            .release_runtime_slot(&front.submission);
                        self.pending_output_batches.pop_front();
                        return Err(error.into());
                    }
                };
                let readbacks = if next_region_index.is_some() {
                    match tickets.into_iter().next() {
                        Some(OutputReadbackTicket::Buffer(ticket)) => {
                            vec![PendingOutputReadback::RuntimeStatus {
                                ticket: OutputReadbackTicket::Buffer(ticket),
                            }]
                        }
                        _ => {
                            self.runtime
                                .executor_mut()?
                                .backend_mut()
                                .release_runtime_slot(&submission);
                            self.pending_output_batches.pop_front();
                            return Err(ProcessingSessionError::UnsupportedCapability {
                                capability: SessionCapability::Buffers,
                            });
                        }
                    }
                } else if self.buffer_output_stream.is_some() {
                    Vec::new()
                } else {
                    match Self::pending_output_readbacks(
                        &self.output_bindings,
                        &self.compiled_plan.plan,
                        &self.output_readback_regions,
                        tickets,
                    ) {
                        Ok(readbacks) => readbacks,
                        Err(error) => {
                            self.runtime
                                .executor_mut()?
                                .backend_mut()
                                .release_runtime_slot(&submission);
                            self.pending_output_batches.pop_front();
                            return Err(error);
                        }
                    }
                };
                front.submission = submission;
                front.submission_ready = false;
                front.values = (0..readbacks.len()).map(|_| None).collect();
                front.readbacks = readbacks;
                front.runtime_region_index = next_region_index;
                front.runtime_repeats_remaining = next_region_index
                    .map(|index| {
                        self.compiled_plan.plan.runtime_repeat_regions()[index].maximum_repeats
                    })
                    .unwrap_or(0);
                if let ReportValue::Available(submissions) = front.report.submissions {
                    front.report.submissions =
                        ReportValue::Available(submissions.saturating_add(1));
                }
                if let ReportValue::Available(copies) = front.report.gpu_copy_count {
                    front.report.gpu_copy_count = ReportValue::Available(copies.saturating_add(
                        if next_region_index.is_some() {
                            1
                        } else {
                            runtime_requests.len()
                        },
                    ));
                }
                if next_region_index.is_none()
                    && let ReportValue::Available(bytes) = front.report.host_output_bytes
                {
                    let output_bytes = requests
                        .iter()
                        .map(|request| match request {
                            OutputReadbackRequest::Buffer { range, .. } => {
                                range.end.saturating_sub(range.start)
                            }
                            OutputReadbackRequest::Texture {
                                texture,
                                width: _,
                                height: _,
                            } => self
                                .compiled_plan
                                .plan
                                .textures()
                                .iter()
                                .find(|resource| resource.id == *texture)
                                .and_then(|resource| resource.desc.byte_size())
                                .unwrap_or_default() as u64,
                            OutputReadbackRequest::TextureRegion {
                                texture, region, ..
                            } => self
                                .compiled_plan
                                .plan
                                .textures()
                                .iter()
                                .find(|resource| resource.id == *texture)
                                .map(|resource| {
                                    u64::from(region.width)
                                        .saturating_mul(u64::from(region.height))
                                        .saturating_mul(
                                            resource.desc.format.bytes_per_texel() as u64
                                        )
                                })
                                .unwrap_or_default(),
                        })
                        .fold(0_u64, u64::saturating_add);
                    front.report.host_output_bytes =
                        ReportValue::Available(bytes.saturating_add(output_bytes));
                }
                return Ok(None);
            }
        } else if let Some(stream) = &mut self.buffer_output_stream {
            let selection = self
                .buffer_output
                .expect("buffer output streaming requires a selected buffer");
            if front.readbacks.is_empty() {
                let remaining = selection.range.size - front.buffer_stream_cursor;
                let page_size = stream.page_bytes.min(remaining);
                let range_start = selection.range.offset + front.buffer_stream_cursor;
                let range = range_start..range_start + page_size;
                let readback = self
                    .runtime
                    .executor_mut()?
                    .backend_mut()
                    .submit_buffer_output_range(
                        &front.descriptor,
                        &front.submission,
                        selection.buffer,
                        range,
                    );
                let (submission, ticket) = match readback {
                    Ok(readback) => readback,
                    Err(error) => {
                        self.runtime
                            .executor_mut()?
                            .backend_mut()
                            .release_runtime_slot(&front.submission);
                        self.pending_output_batches.pop_front();
                        return Err(error.into());
                    }
                };
                front.submission = submission;
                front.submission_ready = false;
                front.readbacks = vec![PendingOutputReadback::Buffer {
                    binding: self.output_bindings.bindings()[0].clone(),
                    ticket: OutputReadbackTicket::Buffer(ticket),
                }];
                front.values = vec![None];
                front.buffer_stream_readback_submissions =
                    front.buffer_stream_readback_submissions.saturating_add(1);
                return Ok(None);
            }

            let readback = match front.values[0]
                .take()
                .expect("completed streamed readback exists")
            {
                GraphOutputValue::Buffer(readback) => readback,
                GraphOutputValue::Texture { .. } => unreachable!("stream output is a buffer"),
                GraphOutputValue::TextureRegion { .. } => {
                    unreachable!("stream output is a buffer")
                }
            };
            let byte_len = readback.as_bytes().len() as u64;
            let descriptor = front.descriptor;
            let binding = match &front.readbacks[0] {
                PendingOutputReadback::Buffer { binding, .. } => binding.clone(),
                PendingOutputReadback::Texture { .. }
                | PendingOutputReadback::RuntimeStatus { .. } => {
                    unreachable!("stream output readback has a buffer binding")
                }
            };
            front.buffer_stream_cursor += byte_len;
            front.buffer_stream_page_count = front.buffer_stream_page_count.saturating_add(1);
            if let ReportValue::Available(output_bytes) = front.report.host_output_bytes {
                front.report.host_output_bytes =
                    ReportValue::Available(output_bytes.saturating_add(byte_len));
            }
            if let ReportValue::Available(copies) = front.report.gpu_copy_count {
                front.report.gpu_copy_count = ReportValue::Available(copies.saturating_add(1));
            }
            let report = front.report.clone();
            if front.buffer_stream_cursor == selection.range.size {
                let complete = BufferOutputStreamEvent::Complete {
                    descriptor,
                    total_bytes: selection.range.size,
                    page_count: front.buffer_stream_page_count,
                    graph_submissions: match report.submissions {
                        ReportValue::Available(submissions) => submissions as u64,
                        ReportValue::Unavailable(_) => 0,
                    },
                    continuation_submissions: front.buffer_stream_continuation_submissions,
                    readback_submissions: front.buffer_stream_readback_submissions,
                };
                self.runtime
                    .executor_mut()?
                    .backend_mut()
                    .release_runtime_slot(&front.submission);
                front.runtime_slot_leased = false;
                self.pending_output_batches.pop_front();
                stream.terminal_events.push_back(complete);
            } else {
                front.readbacks.clear();
                front.values.clear();
                front.submission_ready = true;
            }
            return Ok(Some(GraphOutputBatch {
                descriptor,
                outputs: vec![GraphOutput {
                    name: binding.name,
                    resource: binding.resource,
                    value: GraphOutputValue::Buffer(readback),
                }],
                report,
            }));
        } else if front.runtime_slot_leased {
            self.runtime
                .executor_mut()?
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

    fn discard_front_output_batch(&mut self, submission_completed: bool) {
        let Some(batch) = self.pending_output_batches.pop_front() else {
            return;
        };
        let PendingOutputBatch {
            submission,
            readbacks,
            runtime_slot_leased,
            ..
        } = batch;
        drop(readbacks);
        let backend = self
            .runtime
            .executor_mut()
            .expect("only local sessions enqueue output batches")
            .backend_mut();
        if submission_completed {
            if runtime_slot_leased {
                backend.release_runtime_slot(&submission);
            }
        } else {
            backend.abandon_submission(submission, runtime_slot_leased);
        }
    }

    /// Submits one texture input to the selected buffer output without waiting for completion.
    pub fn submit_buffer(
        &mut self,
        descriptor: FrameDesc,
        pixels: Vec<u8>,
    ) -> Result<(), ProcessingSessionError> {
        self.require_standard_executor()?;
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

    fn buffer_stream_mut(&mut self) -> Result<&mut BufferOutputStream, ProcessingSessionError> {
        self.buffer_output_stream
            .as_mut()
            .ok_or(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::BufferReadback,
            })
    }

    /// Polls one page or completion event from a paged buffer-output session.
    ///
    /// Events are returned in frame order and then increasing byte offset. The next page is not
    /// scheduled while the previously returned [`BufferOutputPage`] is still alive.
    pub fn poll_buffer_page(
        &mut self,
    ) -> Result<Option<BufferOutputStreamEvent>, ProcessingSessionError> {
        self.require_standard_executor()?;
        let stream = self.buffer_stream_mut()?;
        if stream.has_live_page() {
            return Ok(None);
        }
        if let Some(event) = stream.terminal_events.pop_front() {
            return Ok(Some(event));
        }
        let batch = self.poll_outputs_completed_inner()?;
        let stream = self.buffer_stream_mut()?;
        let Some(batch) = batch else {
            return Ok(stream.terminal_events.pop_front());
        };
        let descriptor = batch.descriptor;
        let readback = batch
            .outputs
            .into_iter()
            .find_map(|output| match output.value {
                GraphOutputValue::Buffer(readback) => Some(readback),
                GraphOutputValue::Texture { .. } => None,
                GraphOutputValue::TextureRegion { .. } => None,
            })
            .expect("streamed buffer batch contains one buffer page");
        Ok(Some(stream.issue_page(descriptor, readback)))
    }

    /// Cancels all pending frames in this paged buffer-output session.
    ///
    /// Each frame emits `Cancelled` only after its current submission and readback, if any, have
    /// retired. Pages that have already been returned remain owned by the caller.
    pub fn cancel_buffer_output_stream(&mut self) -> Result<(), ProcessingSessionError> {
        if self.buffer_output_stream.is_none() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::BufferReadback,
            });
        }
        for batch in &mut self.pending_output_batches {
            batch.buffer_stream_cancel_requested = true;
        }
        Ok(())
    }

    /// Polls the oldest buffer output in submission order.
    pub fn poll_buffer_completed(
        &mut self,
    ) -> Result<Option<(FrameDesc, BufferReadback)>, ProcessingSessionError> {
        self.require_standard_executor()?;
        if self.buffer_output.is_none() || self.buffer_output_stream.is_some() {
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
                GraphOutputValue::TextureRegion { .. } => None,
            })
            .expect("buffer session has a buffer output");
        Ok(Some((descriptor, output)))
    }

    /// Processes one texture input and waits for its typed buffer output.
    /// Drain earlier submissions before calling this synchronous method.
    pub fn process_buffer(
        &mut self,
        descriptor: FrameDesc,
        pixels: Vec<u8>,
    ) -> Result<(FrameDesc, BufferReadback), ProcessingSessionError> {
        if self.buffer_output_stream.is_some() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::BufferReadback,
            });
        }
        self.require_standard_executor()?;
        self.require_idle()?;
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
        if self.buffer_output.is_none() || self.buffer_output_stream.is_some() {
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

    fn validate_texture_payload(
        pixels_len: usize,
        expected: TextureDesc,
    ) -> Result<(), ProcessingSessionError> {
        let expected_len = expected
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
        Ok(())
    }

    /// Returns a reusable host upload buffer with at least `len` bytes of capacity.
    pub fn acquire_input_buffer(&mut self, len: usize) -> Vec<u8> {
        self.take_input_buffer(len).0
    }

    fn take_input_buffer(&mut self, len: usize) -> (Vec<u8>, Option<usize>) {
        match self
            .input_pool
            .iter()
            .position(|buffer| buffer.capacity() >= len)
        {
            Some(index) => (self.input_pool.swap_remove(index), Some(index)),
            None => (Vec::with_capacity(len), None),
        }
    }

    // Undo swap_remove in reverse acquisition order to preserve first-fit reuse.
    fn restore_input_buffer(&mut self, buffer: Vec<u8>, index: Option<usize>) {
        if let Some(index) = index {
            let last = self.input_pool.len();
            self.input_pool.push(buffer);
            self.input_pool.swap(index, last);
        }
    }

    fn recycle_input_buffer(&mut self, buffer: Vec<u8>) {
        if self.input_pool.len() < self.capacity {
            self.input_pool.push(buffer);
        }
    }

    /// Submits a borrowed frame while reusing the session's upload allocation.
    pub fn submit_borrowed(
        &mut self,
        descriptor: FrameDesc,
        pixels: &[u8],
    ) -> Result<(), ProcessingSessionError> {
        if self.host_staged {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::ExternalExecution,
            });
        }
        self.require_single_input()?;
        if self.known_payload_budget.is_some() {
            let reusable = self
                .input_pool
                .iter()
                .any(|buffer| buffer.capacity() >= pixels.len());
            self.check_known_payload_budget_for_input(pixels.len(), reusable)?;
        }
        let (mut buffer, index) = self.take_input_buffer(pixels.len());
        if let Err(error) = self.check_known_payload_budget_for_input(buffer.capacity(), false) {
            self.restore_input_buffer(buffer, index);
            return Err(error);
        }
        buffer.clear();
        buffer.extend_from_slice(pixels);
        self.submit(descriptor, buffer)
    }

    /// Submits one synchronized frame batch for the ordered named texture inputs.
    ///
    /// Names and payloads must exactly match the order passed to [`Self::new_with_inputs`]. Each
    /// payload is checked against its own graph texture descriptor; [`FrameDesc::image`] must
    /// match the configured primary input. All sources share the supplied frame timestamp and
    /// index, and the caller is responsible for synchronizing streams. Only inputs whose uploads
    /// contribute to a selected output are copied into session-owned upload storage. Every
    /// declared input still requires a matching name and valid payload. No format conversion
    /// or channel interleaving is done.
    pub fn submit_inputs(
        &mut self,
        descriptor: FrameDesc,
        inputs: &[GraphSessionInput<'_>],
    ) -> Result<(), ProcessingSessionError> {
        self.submit_inputs_with_parameters(descriptor, inputs, GraphParameterSnapshot::empty())
    }

    /// Submits synchronized named inputs with a frame-scoped graph-parameter snapshot.
    ///
    /// Parameter and input validation completes before session-owned upload data is changed.
    /// Each invocation binds its own immutable values to the GPU commands encoded for that frame.
    pub fn submit_inputs_with_parameters(
        &mut self,
        descriptor: FrameDesc,
        inputs: &[GraphSessionInput<'_>],
        parameters: GraphParameterSnapshot,
    ) -> Result<(), ProcessingSessionError> {
        if inputs.len() != self.dynamic_inputs.len() {
            return Err(ProcessingSessionError::NamedInputMismatch {
                index: inputs.len().min(self.dynamic_inputs.len()),
                expected: self
                    .dynamic_inputs
                    .get(inputs.len())
                    .map(|(name, _)| name.clone()),
                actual: inputs
                    .get(self.dynamic_inputs.len())
                    .map(|input| input.name.to_owned()),
            });
        }
        let mut primary_pixels = None;
        for (index, ((expected_name, texture), input)) in
            self.dynamic_inputs.iter().zip(inputs.iter()).enumerate()
        {
            if input.name != expected_name {
                return Err(ProcessingSessionError::NamedInputMismatch {
                    index,
                    expected: Some(expected_name.clone()),
                    actual: Some(input.name.to_owned()),
                });
            }
            let expected = self
                .compiled_plan
                .plan
                .textures()
                .iter()
                .find(|resource| resource.id == *texture)
                .map(|resource| resource.desc)
                .ok_or(GraphError::UnknownTexture { texture: *texture })?;
            if *texture == self.compiled_plan.input {
                Self::validate_frame(&descriptor, input.pixels.len(), expected)?;
            } else {
                Self::validate_texture_payload(input.pixels.len(), expected)?;
            }
            if *texture == self.compiled_plan.input {
                primary_pixels = Some(input.pixels);
            }
        }
        self.require_standard_executor()?;
        if self.host_staged || self.temporal.is_some() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: if self.host_staged {
                    SessionCapability::ExternalExecution
                } else {
                    SessionCapability::TemporalHistory
                },
            });
        }
        if self.pending_len() >= self.capacity {
            return Err(ProcessingSessionError::QueueFull {
                capacity: self.capacity,
            });
        }
        if !parameters.is_empty()
            && (self.buffer_output.is_some()
                || self.buffer_output_stream.is_some()
                || self.object_marker_paged.is_some()
                || self
                    .output_bindings
                    .bindings()
                    .iter()
                    .any(|binding| !matches!(binding.resource, OutputResource::Texture(_))))
        {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::DynamicParameters,
            });
        }
        self.compiled_plan
            .plan
            .validate_parameter_snapshot(&parameters)?;
        let primary_pixels =
            primary_pixels.ok_or_else(|| ProcessingSessionError::NamedInputMismatch {
                index: 0,
                expected: Some("primary input texture".to_owned()),
                actual: None,
            })?;
        let mut input_bytes = Self::checked_capacity_bytes(primary_pixels.len())?;
        let mut auxiliary_inputs = Vec::with_capacity(inputs.len().saturating_sub(1));
        for ((_, texture), input) in self.dynamic_inputs.iter().zip(inputs.iter()) {
            if *texture == self.compiled_plan.input {
                continue;
            }
            let Some(upload_len) =
                self.compiled_plan
                    .plan
                    .passes()
                    .iter()
                    .find_map(|pass| match pass {
                        Pass::Upload {
                            texture: upload_texture,
                            data,
                        } if upload_texture == texture => Some(data.len()),
                        _ => None,
                    })
            else {
                continue;
            };
            let expected_len = input.pixels.len();
            if upload_len != expected_len {
                return Err(ProcessingSessionError::InputLength {
                    expected: expected_len,
                    actual: upload_len,
                });
            }
            input_bytes = Self::checked_payload_add(
                input_bytes,
                Self::checked_capacity_bytes(expected_len)?,
            )?;
            auxiliary_inputs.push((*texture, input.pixels));
        }

        let (mut primary_payload, primary_index) = self.take_input_buffer(primary_pixels.len());
        primary_payload.clear();
        primary_payload.extend_from_slice(primary_pixels);
        let mut staged_auxiliary = Vec::with_capacity(auxiliary_inputs.len());
        for (texture, pixels) in auxiliary_inputs {
            let (mut replacement, index) = self.take_input_buffer(pixels.len());
            replacement.clear();
            replacement.extend_from_slice(pixels);
            staged_auxiliary.push((texture, replacement, index));
        }
        let auxiliary_capacities = staged_auxiliary
            .iter()
            .map(|(texture, payload, _)| (*texture, payload.capacity()))
            .collect::<Vec<_>>();
        if let Err(error) = self.check_known_payload_budget_for_input_batch(
            primary_payload.capacity(),
            &auxiliary_capacities,
        ) {
            for (_, payload, index) in staged_auxiliary.into_iter().rev() {
                self.restore_input_buffer(payload, index);
            }
            self.restore_input_buffer(primary_payload, primary_index);
            return Err(error);
        }

        let mut replaced_uploads = Vec::with_capacity(staged_auxiliary.len());
        for (texture, replacement, _) in staged_auxiliary {
            match self.compiled_plan.plan.replace_upload(texture, replacement) {
                Ok(previous) => replaced_uploads.push((texture, previous)),
                Err(error) => {
                    for (replaced_texture, previous) in replaced_uploads.into_iter().rev() {
                        let _ = self
                            .compiled_plan
                            .plan
                            .replace_upload(replaced_texture, previous);
                    }
                    self.recycle_input_buffer(primary_payload);
                    return Err(error.into());
                }
            }
        }

        let result = self.submit_output_batch(descriptor, primary_payload, parameters, input_bytes);
        if result.is_err() {
            for (texture, previous) in replaced_uploads.into_iter().rev() {
                let current = self.compiled_plan.plan.replace_upload(texture, previous)?;
                self.recycle_input_buffer(current);
            }
        } else {
            for (_, previous) in replaced_uploads {
                self.recycle_input_buffer(previous);
            }
        }
        result
    }

    /// Submits one frame without waiting for GPU completion.
    /// Sessions with multiple named inputs require [`Self::submit_inputs`] for every frame.
    pub fn submit(
        &mut self,
        descriptor: FrameDesc,
        pixels: Vec<u8>,
    ) -> Result<(), ProcessingSessionError> {
        self.require_standard_executor()?;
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
        if !self.output_readback_regions.is_empty() {
            return Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::TemporalHistory,
            });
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
        self.check_known_payload_budget_for_input(pixels.capacity(), false)?;
        let previous_pixels = self
            .compiled_plan
            .plan
            .replace_upload(self.compiled_plan.input, pixels)
            .map_err(ProcessingSessionError::from)?;
        self.recycle_input_buffer(previous_pixels);
        let (submission, readback, history_slot, temporal) = if let Some(runtime) =
            self.temporal.as_mut()
        {
            let history_texture = runtime.history_texture;
            let backend = self.runtime.executor_mut()?.backend_mut();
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
            let (submission, readback) = self
                .runtime
                .executor_mut()?
                .backend_mut()
                .execute_with_readback(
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
    /// Use [`Self::poll_outputs_completed`] for buffer-only or region outputs.
    /// An incompatible readback request leaves the pending batch in place.
    pub fn poll_completed(&mut self) -> Result<Option<ProcessedFrame>, ProcessingSessionError> {
        self.require_texture_readback()?;
        if self.temporal.is_none() {
            let Some(batch) = self.poll_outputs_completed()? else {
                return Ok(None);
            };
            let descriptor = batch.descriptor;
            let (output_descriptor, output) = batch
                .outputs
                .into_iter()
                .find_map(|output| match output.value {
                    GraphOutputValue::Texture { descriptor, pixels } => Some((descriptor, pixels)),
                    GraphOutputValue::TextureRegion { .. } => None,
                    GraphOutputValue::Buffer(_) => None,
                })
                .ok_or(ProcessingSessionError::UnsupportedCapability {
                    capability: SessionCapability::BufferReadback,
                })?;
            return Ok(Some(ProcessedFrame {
                descriptor: FrameDesc {
                    image: output_descriptor,
                    ..descriptor
                },
                pixels: output,
                temporal: None,
            }));
        }
        let Some(front) = self.pending.front_mut() else {
            return Ok(None);
        };
        if !front.submission_ready {
            front.submission_ready = self
                .runtime
                .executor_mut()?
                .poll_submission(&mut front.submission)?
                == SubmissionStatus::Ready;
        }
        if front.pixels.is_none() {
            front.pixels = self
                .runtime
                .executor_mut()?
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

    /// Processes one frame synchronously through an idle graph session.
    ///
    /// Drain earlier submissions first. Pending results remain queued on a busy error.
    pub fn process(
        &mut self,
        descriptor: FrameDesc,
        pixels: Vec<u8>,
    ) -> Result<ProcessedFrame, ProcessingSessionError> {
        self.require_synchronous_texture()?;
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
        E: fluxen_gpu::ExternalPassExecutor,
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
        self.recycle_input_buffer(previous_pixels);

        let output_tensor = self
            .compiled_plan
            .plan
            .tensor_conversions()
            .iter()
            .find(|conversion| {
                conversion.kind == fluxen_gpu::TensorConversionKind::ImageToTensor
                    && conversion.texture == self.compiled_plan.output
            })
            .map(|conversion| conversion.tensor)
            .expect("host-staged preflight requires a final image-to-tensor conversion");
        let mut bridge = WgpuHostTensorBridge::new();
        let (report, host_outputs) = {
            let backend = self.runtime.executor_mut()?.backend_mut();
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

    fn processed_to_frame(
        &self,
        processed: ProcessedFrame,
    ) -> Result<Frame, ProcessingSessionError> {
        let descriptor = processed.descriptor;
        let color = self
            .compiled_plan
            .plan
            .textures()
            .iter()
            .find(|texture| texture.id == self.compiled_plan.output)
            .and_then(|texture| texture.image.as_ref())
            .map_or(descriptor.color, |image| image.color);
        let image = ImageBuffer::from_raw(
            descriptor.image.extent.width,
            descriptor.image.extent.height,
            descriptor.image.format,
            processed.pixels,
            color,
        )
        .map_err(|error| ProcessingSessionError::Frame(FrameError::Image(error)))?;
        Frame::new(image, descriptor.index, descriptor.timestamp)
            .map_err(ProcessingSessionError::Frame)
    }
    /// Processes an owned frame while preserving its index and presentation timestamp.
    ///
    /// The output uses the selected image's declared color metadata when available.
    /// A plain texture inherits the submitted color metadata. Pending work yields
    /// [`ProcessingSessionError::SessionBusy`] before submission.
    pub fn process_frame(&mut self, frame: Frame) -> Result<Frame, ProcessingSessionError> {
        let processed = self.process(frame.descriptor(), frame.image.pixels)?;
        self.processed_to_frame(processed)
    }

    /// Processes a finite frame batch with bounded in-flight GPU work and ordered results.
    /// A busy session returns an error before advancing the input iterator.
    pub fn process_frames<I>(&mut self, frames: I) -> Result<Vec<Frame>, ProcessingSessionError>
    where
        I: IntoIterator<Item = Frame>,
    {
        self.require_synchronous_texture()?;
        let mut outputs = Vec::new();
        for frame in frames {
            while self.pending_len() >= self.capacity {
                if let Some(processed) = self.poll_completed()? {
                    outputs.push(self.processed_to_frame(processed)?);
                } else {
                    std::thread::yield_now();
                }
            }
            self.submit(frame.descriptor(), frame.image.pixels)?;
            if let Some(processed) = self.poll_completed()? {
                outputs.push(self.processed_to_frame(processed)?);
            }
        }
        for processed in self.finish()? {
            outputs.push(self.processed_to_frame(processed)?);
        }
        Ok(outputs)
    }

    /// Processes frames incrementally and forwards completed results to a caller-owned sink.
    /// A busy session returns an error before advancing the iterator or invoking the sink.
    pub fn process_stream<I, F>(
        &mut self,
        frames: I,
        mut sink: F,
    ) -> Result<(), ProcessingSessionError>
    where
        I: IntoIterator<Item = Frame>,
        F: FnMut(Frame) -> Result<(), ProcessingSessionError>,
    {
        self.require_synchronous_texture()?;
        for frame in frames {
            while self.pending_len() >= self.capacity {
                if let Some(processed) = self.poll_completed()? {
                    sink(self.processed_to_frame(processed)?)?;
                } else {
                    std::thread::yield_now();
                }
            }
            self.submit(frame.descriptor(), frame.image.pixels)?;
            if let Some(processed) = self.poll_completed()? {
                sink(self.processed_to_frame(processed)?)?;
            }
        }
        for processed in self.finish()? {
            sink(self.processed_to_frame(processed)?)?;
        }
        Ok(())
    }

    /// Submits one frame with graph parameters that belong only to this frame.
    ///
    /// Empty snapshots retain the behavior of [`Self::submit`]. Non-empty snapshots are
    /// supported for the standard texture-output path; temporal and specialized session modes
    /// return a typed unsupported-capability error.
    pub fn submit_with_parameters(
        &mut self,
        descriptor: FrameDesc,
        pixels: Vec<u8>,
        parameters: GraphParameterSnapshot,
    ) -> Result<(), ProcessingSessionError> {
        if parameters.is_empty() {
            return self.submit(descriptor, pixels);
        }
        self.submit_outputs_with_parameters(descriptor, pixels, parameters)
    }

    /// Drains all in-flight frames in submission order.
    pub fn finish(&mut self) -> Result<Vec<ProcessedFrame>, ProcessingSessionError> {
        self.require_texture_readback()?;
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

fn aligned_blend_inputs(
    plan: &fluxen_gpu::RenderPlan,
    primary: fluxen_gpu::TextureId,
) -> HashSet<fluxen_gpu::TextureId> {
    use fluxen_gpu::TextureId;

    #[derive(Clone, Copy)]
    enum Source {
        Input(TextureId),
        Blend(usize),
    }

    struct Layer {
        connected: bool,
        colors: [Option<Source>; 2],
        matte: Option<Source>,
    }

    let extents: HashMap<_, _> = plan
        .textures()
        .iter()
        .map(|texture| (texture.id, texture.desc.extent))
        .collect();
    let mut sources: HashMap<_, _> = extents.keys().map(|&id| (id, Source::Input(id))).collect();
    let mut layers: Vec<Layer> = Vec::new();
    for pass in plan.passes() {
        let writes = match pass {
            Pass::Upload { texture, .. } => {
                sources.insert(*texture, Source::Input(*texture));
                continue;
            }
            Pass::Compute(pass) => {
                if let [output] = pass.writes.as_slice() {
                    let source = match pass.reads.as_slice() {
                        [input]
                            if extents.get(input) == extents.get(output)
                                || plan.shader_source(&pass.shader)
                                    == Some(fluxen_algorithms::WARP_AFFINE_WGSL) =>
                        {
                            sources.get(input).copied()
                        }
                        [base, foreground, matte]
                            if extents.get(base) == extents.get(foreground)
                                && extents.get(base) == extents.get(output)
                                && plan.shader_source(&pass.shader)
                                    == Some(fluxen_algorithms::BLEND_WGSL) =>
                        {
                            let colors = [base, foreground].map(|id| sources.get(id).copied());
                            let connected = colors.iter().flatten().any(|source| match *source {
                                Source::Input(id) => id == primary,
                                Source::Blend(index) => layers[index].connected,
                            });
                            let index = layers.len();
                            layers.push(Layer {
                                connected,
                                colors,
                                matte: sources.get(matte).copied(),
                            });
                            Some(Source::Blend(index))
                        }
                        _ => None,
                    };
                    if let Some(source) = source {
                        sources.insert(*output, source);
                        continue;
                    }
                }
                &pass.writes
            }
            Pass::MixedCompute(pass) => &pass.writes,
            Pass::CopyTexture { destination, .. } => {
                sources.remove(destination);
                continue;
            }
            _ => continue,
        };
        for texture in writes {
            sources.remove(texture);
        }
    }

    // Visit each shared layer once, including siblings of the primary color branch.
    let mut inputs = HashSet::new();
    for index in (0..layers.len()).rev() {
        if !layers[index].connected {
            continue;
        }
        let layer = &layers[index];
        for source in layer.colors.into_iter().chain([layer.matte]).flatten() {
            match source {
                Source::Input(id) => {
                    inputs.insert(id);
                }
                Source::Blend(parent) => layers[parent].connected = true,
            }
        }
    }
    inputs
}

fn supports_graph_session_format(format: fluxen_core::PixelFormat) -> bool {
    matches!(
        format,
        fluxen_core::PixelFormat::Rgba8
            | fluxen_core::PixelFormat::Rgba16
            | fluxen_core::PixelFormat::Rgba16Float
            | fluxen_core::PixelFormat::Rgba32Float
            | fluxen_core::PixelFormat::R16Float
            | fluxen_core::PixelFormat::R32Float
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

#[cfg(test)]
mod input_pool_tests {
    use super::*;
    use fluxen_core::{AlphaMode, ColorMetadata, ColorSpace, Timestamp};

    #[test]
    fn selectable_output_variants_keep_only_the_requested_dependency_closure() {
        use crate::graph::{BlurNode, SobelNode};
        use fluxen_algorithms::GaussianBlur;

        let descriptor = TextureDesc::rgba8_2d(
            17,
            13,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
        );
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(descriptor).expect("import input");
        graph
            .add_upload(input, vec![0; descriptor.byte_size().unwrap()])
            .expect("add dynamic frame upload");
        let edge = graph.attach(SobelNode::new(input)).expect("attach Sobel");
        let edge_blur = graph
            .attach(BlurNode::new(
                edge,
                GaussianBlur::new(2, 1.0).expect("valid blur"),
            ))
            .expect("attach output blur");
        let unrelated_blur = graph
            .attach(BlurNode::new(
                input,
                GaussianBlur::new(1, 0.75).expect("valid blur"),
            ))
            .expect("attach unrelated branch");
        let full_plan = graph.finish().expect("finish complete graph");
        let full_pass_ids = full_plan.pass_ids().to_vec();

        let selected = GraphOutputs::try_new(vec![OutputBinding::new(
            "edge",
            OutputResource::Texture(edge),
        )])
        .expect("valid intermediate output");
        let (edge_plan, ranges, _) =
            GraphSession::compile_outputs_plan_from_full(full_plan.clone(), input, &selected)
                .expect("compile intermediate output variant");

        assert_eq!(ranges, [None]);
        assert_eq!(edge_plan.output, edge);
        assert_eq!(edge_plan.output_desc.extent, descriptor.extent);
        assert_eq!(edge_plan.output_desc.format, descriptor.format);
        assert_eq!(
            edge_plan.plan.pass_ids(),
            &[full_pass_ids[0], full_pass_ids[1]]
        );
        let [Pass::Upload { texture, data }, Pass::Compute(sobel)] = edge_plan.plan.passes() else {
            panic!("Sobel output variant must contain only its upload and Sobel dispatch");
        };
        assert_eq!(*texture, input);
        assert_eq!(data.len(), descriptor.byte_size().unwrap());
        assert_eq!(sobel.shader.as_str(), "motionforge.sobel.gradient");
        assert_eq!(sobel.reads, [input]);
        assert_eq!(sobel.writes, [edge]);
        assert_eq!(sobel.workgroups, [2, 1, 1]);
        assert_eq!(sobel.parameters.len(), 16);
        assert_eq!(&sobel.parameters[..4], &17_u32.to_ne_bytes());
        assert_eq!(&sobel.parameters[4..8], &13_u32.to_ne_bytes());

        let final_output = GraphOutputs::try_new(vec![OutputBinding::new(
            "edge_blur",
            OutputResource::Texture(edge_blur),
        )])
        .expect("valid terminal output");
        let (final_plan, _, _) =
            GraphSession::compile_outputs_plan_from_full(full_plan, input, &final_output)
                .expect("compile terminal output variant");
        assert_eq!(final_plan.output, edge_blur);
        assert_eq!(final_plan.plan.pass_ids(), &full_pass_ids[..4]);
        assert_eq!(final_plan.plan.passes().len(), 4);
        let final_compute = final_plan
            .plan
            .passes()
            .iter()
            .filter_map(|pass| match pass {
                Pass::Compute(pass) => Some(pass),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(final_compute.len(), 3);
        assert_eq!(
            final_compute[0].shader.as_str(),
            "motionforge.sobel.gradient"
        );
        assert_eq!(
            final_compute[1].shader.as_str(),
            "motionforge.gaussian.horizontal"
        );
        assert_eq!(
            final_compute[2].shader.as_str(),
            "motionforge.gaussian.vertical"
        );
        assert_eq!(final_compute[0].writes, [edge]);
        assert_eq!(final_compute[1].reads, [edge]);
        assert_eq!(final_compute[2].writes, [edge_blur]);
        assert!(
            final_compute
                .iter()
                .all(|pass| pass.workgroups == [2, 1, 1])
        );
        assert_eq!(
            final_compute[1].parameters, final_compute[2].parameters,
            "the two blur axes must carry the same declared radius and sigma"
        );
        assert!(
            final_compute
                .iter()
                .all(|pass| !pass.writes.contains(&unrelated_blur))
        );
    }

    #[test]
    fn selectable_source_does_not_retain_dynamic_input_upload_capacity() {
        let image = TextureDesc::rgba8_2d(
            17,
            13,
            fluxen_core::TextureUsage::SAMPLED
                | fluxen_core::TextureUsage::COPY_DST
                | fluxen_core::TextureUsage::COPY_SRC,
        );
        let input_bytes = image.byte_size().expect("known image byte size");
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(image).expect("import input");
        graph
            .add_upload(input, vec![17; input_bytes])
            .expect("add dynamic input");
        let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
            "input",
            OutputResource::Texture(input),
        )])
        .expect("valid output binding");
        let session = match GraphSession::new_with_selectable_outputs(graph, input, outputs, 1) {
            Ok(session) => session,
            Err(ProcessingSessionError::Backend(error))
                if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") =>
            {
                eprintln!("skipping selectable output upload retention contract: {error}");
                return;
            }
            Err(error) => panic!("selectable output session setup failed: {error}"),
        };
        let source_capacity = GraphSession::dynamic_upload_capacity(
            &session
                .selectable_output_source
                .as_ref()
                .expect("selectable source is retained")
                .plan,
            input,
        );
        let active_capacity =
            GraphSession::dynamic_upload_capacity(&session.compiled_plan.plan, input);
        assert_eq!(
            source_capacity, 0,
            "retained source omits frame payload bytes"
        );
        assert_eq!(active_capacity, input_bytes);
        assert_eq!(
            session
                .known_payload_estimate()
                .unwrap()
                .retained_upload_capacity_bytes,
            (source_capacity + active_capacity) as u64,
            "all distinct dynamic upload allocations must be reported"
        );
    }

    #[test]
    fn paged_object_marker_gpu_reservation_covers_overlapping_phase_backends() {
        assert_eq!(
            paged_object_marker_peak_gpu_payload_bytes(100, 40, 70)
                .expect("bounded phase reservations"),
            170,
            "the upstream backend overlaps each child backend"
        );
        assert!(matches!(
            paged_object_marker_peak_gpu_payload_bytes(u64::MAX, 1, 1),
            Err(ProcessingSessionError::ObjectMarkerPagedInvalidContract)
        ));
    }

    #[test]
    fn recycled_input_pool_retention_stays_within_session_capacity() {
        let image = TextureDesc::rgba8_2d(
            1,
            1,
            fluxen_core::TextureUsage::SAMPLED
                | fluxen_core::TextureUsage::COPY_DST
                | fluxen_core::TextureUsage::COPY_SRC,
        );
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(image).expect("import input");
        graph
            .add_upload(input, vec![0, 0, 0, 255])
            .expect("upload input");
        let mut session = match GraphSession::new(graph, input, input, 1) {
            Ok(session) => session,
            Err(ProcessingSessionError::Backend(error)) => {
                if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                    panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu session setup failed: {error}");
                }
                eprintln!("skipping input-pool retention contract: {error}");
                return;
            }
            Err(error) => panic!("input-pool session setup failed: {error}"),
        };
        let descriptor = FrameDesc {
            image,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };

        for index in 0..4 {
            let mut frame = descriptor;
            frame.index = index;
            session
                .submit_outputs(frame, vec![index as u8, 0, 0, 255])
                .expect("submit frame");
            loop {
                if session.poll_outputs_completed().unwrap().is_some() {
                    break;
                }
                std::thread::yield_now();
            }

            let retained_bytes = session.input_pool.iter().map(Vec::capacity).sum::<usize>();
            assert!(
                session.input_pool.len() <= session.capacity,
                "retained input buffer count {} exceeds session capacity {} after frame {index}",
                session.input_pool.len(),
                session.capacity
            );
            assert!(
                retained_bytes <= session.capacity * 4,
                "retained input allocation {retained_bytes} bytes exceeds session budget {} after frame {index}",
                session.capacity * 4
            );
        }
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[test]
    fn paged_object_marker_generation_exhaustion_is_typed_and_retires_capacity() {
        use crate::algorithm_nodes::ObjectMarkerNode;
        use fluxen_core::{AlphaMode, ColorMetadata, ColorSpace, Timestamp};
        use fluxen_gpu::RenderGraph;

        let (width, height) = (17_u32, 9_u32);
        let descriptor = TextureDesc::rgba8_2d(
            width,
            height,
            fluxen_core::TextureUsage::SAMPLED | fluxen_core::TextureUsage::COPY_DST,
        );
        let mut pixels = vec![0_u8; (width * height * 4) as usize];
        for pixel in pixels.as_chunks_mut::<4>().0 {
            pixel[3] = 255;
        }
        for y in 2..7 {
            for x in 2..15 {
                let offset = ((y * width + x) * 4) as usize;
                pixels[offset..offset + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(descriptor).expect("import input");
        graph
            .add_upload(input, pixels.clone())
            .expect("upload deterministic mask");
        let output = graph
            .attach(ObjectMarkerNode::new(input))
            .expect("declare Object Marker node");
        let scratch_directory = std::env::temp_dir().join(format!(
            "motionforge-paged-exhaustion-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock is after Unix epoch")
                .as_nanos()
        ));
        std::fs::create_dir(&scratch_directory).expect("create isolated scratch root");
        let options = super::ObjectMarkerPagedOptions {
            scratch_directory: scratch_directory.clone(),
            maximum_scratch_payload_bytes: u64::from(width) * u64::from(height) * 8,
            maximum_host_payload_bytes: 1_000_000,
            maximum_gpu_payload_bytes: 1_000_000_000,
            maximum_transfer_staging_bytes: 1_000_000,
        };
        let mut session = match GraphSession::new_object_marker_paged(graph, input, output, options)
        {
            Ok(session) => session,
            Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") => {
                panic!("required GPU cannot create paged Object Marker session: {error}");
            }
            Err(error) => {
                eprintln!("skipping paged watershed exhaustion contract: {error}");
                return;
            }
        };
        session.set_object_marker_paged_generation_limit_for_test(1);
        let frame = FrameDesc {
            image: descriptor,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 19,
        };
        session
            .submit_outputs(frame, pixels.clone())
            .expect("submit frame before forced one-generation limit");

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            match session.poll_outputs_completed() {
                Ok(Some(batch)) => panic!(
                    "generation exhaustion must never publish partial output: {:?}",
                    batch
                        .outputs
                        .iter()
                        .map(|output| &output.name)
                        .collect::<Vec<_>>()
                ),
                Ok(None) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "one-generation watershed must exhaust within the bounded poll window"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                Err(ProcessingSessionError::ObjectMarkerPaged(error)) => {
                    assert!(matches!(
                        *error,
                        ObjectWatershedPagedSessionError::GenerationExhausted { limit: 1 }
                    ));
                    break;
                }
                Err(error) => panic!("unexpected paged watershed exhaustion error: {error}"),
            }
        }
        assert_eq!(
            session.pending_len(),
            0,
            "exhaustion retires the frame lease"
        );
        assert_eq!(
            session.object_marker_paged_progress(),
            Some(ObjectMarkerPagedProgress::Ready),
            "exhaustion restores the session to its ready phase"
        );
        assert_eq!(
            std::fs::read_dir(&scratch_directory)
                .expect("inspect isolated scratch root")
                .count(),
            0,
            "generation exhaustion removes its private scratch files"
        );
        std::fs::remove_dir(&scratch_directory).expect("remove isolated scratch root");
        session
            .submit_outputs(frame, pixels)
            .expect("the capacity-one session accepts another frame after exhaustion");
        assert_eq!(session.pending_len(), 1);
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[test]
    fn paged_object_marker_page_readback_failure_is_typed_and_cleans_up() {
        use crate::algorithm_nodes::{ObjectMarkerConfig, ObjectMarkerNode};
        use fluxen_core::{AlphaMode, ColorMetadata, ColorSpace, Timestamp};
        use fluxen_gpu::RenderGraph;

        let (width, height) = (17_u32, 9_u32);
        let descriptor = TextureDesc::rgba8_2d(
            width,
            height,
            fluxen_core::TextureUsage::SAMPLED | fluxen_core::TextureUsage::COPY_DST,
        );
        let mut pixels = vec![0_u8; (width * height * 4) as usize];
        for pixel in pixels.as_chunks_mut::<4>().0 {
            pixel[3] = 255;
        }
        for y in 2..7 {
            for x in 2..15 {
                let offset = ((y * width + x) * 4) as usize;
                pixels[offset..offset + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(descriptor).expect("import input");
        graph
            .add_upload(input, pixels.clone())
            .expect("upload deterministic mask");
        let output = graph
            .attach(ObjectMarkerNode::with_config(
                input,
                ObjectMarkerConfig {
                    include_contours: false,
                    ..ObjectMarkerConfig::default()
                },
            ))
            .expect("declare Object Marker node");
        let scratch_directory = std::env::temp_dir().join(format!(
            "motionforge-paged-readback-failure-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock is after Unix epoch")
                .as_nanos()
        ));
        std::fs::create_dir(&scratch_directory).expect("create isolated scratch root");
        let options = ObjectMarkerPagedOptions {
            scratch_directory: scratch_directory.clone(),
            maximum_scratch_payload_bytes: u64::from(width) * u64::from(height) * 8,
            maximum_host_payload_bytes: 1_000_000,
            maximum_gpu_payload_bytes: 1_000_000_000,
            maximum_transfer_staging_bytes: 1_000_000,
        };
        let mut session = match GraphSession::new_object_marker_paged(graph, input, output, options)
        {
            Ok(session) => session,
            Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") => {
                panic!("required GPU cannot create paged Object Marker session: {error}");
            }
            Err(error) => {
                eprintln!("skipping paged readback-failure contract: {error}");
                std::fs::remove_dir(&scratch_directory).expect("remove unused scratch root");
                return;
            }
        };
        session.inject_next_object_marker_paged_readback_failure_for_test();
        let frame = FrameDesc {
            image: descriptor,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 23,
        };
        session
            .submit_outputs(frame, pixels)
            .expect("submit before injected page readback failure");

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            match session.poll_outputs_completed() {
                Ok(Some(_)) => panic!("backend readback failure must not publish output"),
                Ok(None) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "injected page readback failure must surface within the bounded poll window"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                Err(ProcessingSessionError::ObjectMarkerPaged(error)) => {
                    assert!(matches!(
                        *error,
                        ObjectWatershedPagedSessionError::Session(ProcessingSessionError::Backend(
                            WgpuBackendError::Map(_)
                        ))
                    ));
                    break;
                }
                Err(error) => panic!("unexpected paged readback failure: {error}"),
            }
        }
        assert_eq!(
            session.pending_len(),
            0,
            "readback failure retires frame lease"
        );
        assert_eq!(
            session.object_marker_paged_progress(),
            Some(ObjectMarkerPagedProgress::Ready)
        );
        assert_eq!(
            std::fs::read_dir(&scratch_directory)
                .expect("inspect isolated scratch root")
                .count(),
            0,
            "readback failure cleans page-generation scratch files"
        );
        std::fs::remove_dir(&scratch_directory).expect("remove isolated scratch root");
    }
}
