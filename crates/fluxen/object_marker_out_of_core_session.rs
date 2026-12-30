use crate::algorithm_nodes::ObjectMarkerNode;
#[cfg(all(test, feature = "internal-candidate-tests"))]
use crate::object_marker_out_of_core_pipeline::prepare_marker_inputs;
#[cfg(feature = "internal-candidate-tests")]
use crate::watershed_page_session::{
    ObjectWatershedFrontierPagedSession, preflight_object_marker_frontier_page_graph,
};
use crate::{
    algorithm_nodes::{ObjectMarkerConfig, ObjectMarkerOutput},
    object_marker_out_of_core_pipeline::{
        PreparedMarkerError, PreparedMarkerInputContext, PreparedMarkerOptions,
        PreparedMarkerPhase, estimate_prepared_marker_inputs,
        prepare_marker_inputs_with_opened_mask,
    },
    watershed_page_session::{
        ObjectWatershedPagedSession, ObjectWatershedPagedSessionError, PagedWatershedOptions,
        configured_page_shape, preflight_object_marker_page_graph,
    },
};
use fluxen_algorithms::add_object_watershed_to_graph_until_converged_with_submission_group;
#[cfg(feature = "internal-candidate-tests")]
use fluxen_algorithms::add_object_watershed_to_graph_until_converged_with_temporal_block;
use fluxen_algorithms::{
    ContourEdgeIdentity, ContourEdgeRecord, ContourEdgeStitcher, ContourStitchBudget,
    ContourStitchError, ContourStitchStreamError, ObjectMarkerOutOfCoreMaskPageSource,
    ObjectMarkerOutOfCorePageOrder, ScratchIoByteCounts, StitchedContourRing,
};
use fluxen_core::{
    AlphaMode, BufferDesc, BufferRange, BufferUsage, ColorMetadata, ColorSpace, FrameDesc,
    TextureDesc, TextureUsage, Timestamp,
};
use fluxen_core::{CancellationToken, Extent, PixelFormat};
use fluxen_gpu::GraphNode;
use fluxen_gpu::RenderGraph;
use fluxen_wgpu::WgpuBackend;
use std::{
    error::Error,
    fmt, io,
    panic::{AssertUnwindSafe, catch_unwind},
    path::PathBuf,
    sync::{
        Arc, Mutex,
        mpsc::{Receiver, TryRecvError, sync_channel},
    },
    thread::{self, JoinHandle},
};

use crate::session::GraphSession;

/// A page source for tightly packed raw RGBA image data.
pub trait ObjectMarkerOutOfCorePageSource: Send + 'static {
    /// Fills one page and returns the number of bytes written.
    ///
    /// Calls are synchronous and must return in bounded time. The token is cancelled when the
    /// session is cancelled or dropped; implementations should check it during long I/O.
    fn read_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        destination: &mut [u8],
        cancellation: &CancellationToken,
    ) -> io::Result<usize>;
}

/// Transactional destination for final labels and optional stitched contours.
pub trait ObjectMarkerOutOfCoreResultSink: Send + 'static {
    /// Begins one unpublished transaction. Failure must leave no active transaction.
    fn begin(&mut self, extent: Extent, expected_label_pages: u64) -> io::Result<()>;
    /// Writes one complete row-major label page into the active transaction.
    fn write_label_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        labels: &[u32],
        cancellation: &CancellationToken,
    ) -> io::Result<()>;
    /// Writes one complete stitched ring into the active transaction.
    fn write_contour_ring(
        &mut self,
        ring: StitchedContourRing,
        cancellation: &CancellationToken,
    ) -> io::Result<()>;
    /// Atomically publishes the transaction.
    fn commit(&mut self) -> io::Result<()>;
    /// Discards all staged output after a failure. This method must not unwind.
    fn abort(&mut self) -> io::Result<()>;
}

/// Limits and page layout for one session-owned out-of-core Object Marker run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutOfCoreOptions {
    /// Width of source, preprocessing, and final label pages.
    pub page_width: u32,
    /// Height of source, preprocessing, and final label pages.
    pub page_height: u32,
    /// Optional GPU watershed page extent. `None` selects the frame-sized page up to the
    /// implementation's device-safe maximum; explicit dimensions must be in `16..=2048`.
    pub watershed_page_shape: Option<ObjectMarkerWatershedPageShape>,
    /// Source visitation order. Sink pages are always written row-major.
    pub page_order: ObjectMarkerOutOfCorePageOrder,
    /// Existing directory for the session-owned scratch workspace.
    pub scratch_directory: PathBuf,
    /// Maximum aggregate logical scratch payload for all overlapping pipeline phases.
    pub maximum_scratch_payload_bytes: u64,
    /// Maximum known host payload live in one pipeline phase.
    pub maximum_host_payload_bytes: u64,
    /// Maximum conservative peak GPU payload for the page graph.
    pub maximum_gpu_payload_bytes: u64,
    /// Maximum page readback and upload staging payload.
    pub maximum_transfer_staging_bytes: u64,
    /// Maximum contour stitch scratch payload.
    pub maximum_contour_scratch_bytes: u64,
    /// Maximum completed contour result payload.
    pub maximum_contour_result_bytes: u64,
    /// Maximum conservative sum of the six known payload-category estimates.
    ///
    /// This is a logical admission bound and may conservatively count payload represented in
    /// more than one category. It does not cap process RSS, physical VRAM, or opaque driver data.
    pub maximum_total_known_payload_bytes: u64,
    /// Optional cooperative budget shared by sessions that must be admitted together.
    ///
    /// Sessions participate only when they receive clones of the same budget handle. The budget
    /// reserves the paged estimate before worker startup and any resident-route delta before GPU
    /// dispatch. It is not a physical RSS or VRAM limit.
    pub shared_resource_budget: Option<ObjectMarkerOutOfCoreResourceBudget>,
    /// Optional exact byte counters for scratch handles used by this run.
    ///
    /// Counting adds atomic operations to scratch reads and writes. Leave unset for normal runs.
    pub scratch_io_counts: Option<ScratchIoByteCounts>,
}

/// Two-dimensional GPU page dimensions for the iterative watershed stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectMarkerWatershedPageShape {
    /// Requested page width, validated in `16..=2048` during preflight.
    pub width: u32,
    /// Requested page height, validated in `16..=2048` during preflight.
    pub height: u32,
}

impl ObjectMarkerWatershedPageShape {
    /// Declares a watershed page shape; range validation occurs during OOC preflight.
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }
}

/// Cooperative logical payload limit shared by explicitly connected OOC Object Marker sessions.
///
/// Cloning this value shares the same reservation counter. Independently constructed budgets do
/// not coordinate, and this estimate excludes allocator overhead, OS caches, other sessions that
/// do not use this handle, and opaque driver or device allocations.
#[derive(Clone, Debug)]
pub struct ObjectMarkerOutOfCoreResourceBudget {
    maximum_bytes: u64,
    reserved_bytes: Arc<Mutex<u64>>,
}

impl ObjectMarkerOutOfCoreResourceBudget {
    /// Creates a shared logical budget with the supplied maximum reservation.
    pub fn new(maximum_bytes: u64) -> Self {
        Self {
            maximum_bytes,
            reserved_bytes: Arc::new(Mutex::new(0)),
        }
    }

    /// Returns the configured shared logical payload maximum.
    pub const fn maximum_bytes(&self) -> u64 {
        self.maximum_bytes
    }

    /// Returns bytes currently reserved by workers using this shared handle.
    pub fn reserved_bytes(&self) -> u64 {
        *self
            .reserved_bytes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) fn reserve(
        &self,
        requested_bytes: u64,
    ) -> Result<ObjectMarkerOutOfCoreResourceReservation, ObjectMarkerOutOfCoreSessionError> {
        let mut reserved = self
            .reserved_bytes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let required_bytes = reserved
            .checked_add(requested_bytes)
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        if required_bytes > self.maximum_bytes {
            return Err(
                ObjectMarkerOutOfCoreSessionError::SharedResourceBudgetExceeded {
                    maximum_bytes: self.maximum_bytes,
                    reserved_bytes: *reserved,
                    requested_bytes,
                },
            );
        }
        *reserved = required_bytes;
        Ok(ObjectMarkerOutOfCoreResourceReservation {
            budget: self.clone(),
            bytes: requested_bytes,
        })
    }
}

impl PartialEq for ObjectMarkerOutOfCoreResourceBudget {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.reserved_bytes, &other.reserved_bytes)
    }
}

impl Eq for ObjectMarkerOutOfCoreResourceBudget {}

pub(crate) struct ObjectMarkerOutOfCoreResourceReservation {
    budget: ObjectMarkerOutOfCoreResourceBudget,
    bytes: u64,
}

impl Drop for ObjectMarkerOutOfCoreResourceReservation {
    fn drop(&mut self) {
        let mut reserved = self
            .budget
            .reserved_bytes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        debug_assert!(*reserved >= self.bytes);
        *reserved = reserved.saturating_sub(self.bytes);
    }
}

/// Category of a logical payload quota rejection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectMarkerOutOfCoreBudgetKind {
    /// Scratch files across overlapping phases.
    ScratchStorage,
    /// Host page buffers and worker-owned stage payloads.
    HostWorkingSet,
    /// GPU page graph resources.
    GpuPayload,
    /// Transfer upload and readback staging.
    TransferStaging,
    /// Contour edge collection and stitching state.
    ContourScratch,
    /// Returned contour rings.
    ContourResult,
    /// Conservative sum of all known logical payload categories.
    AggregateKnownPayload,
}

/// Checked known-payload estimates for one complete OOC run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutOfCorePayloadEstimate {
    /// Aggregate scratch bytes including concurrent preprocessing and watershed generations.
    pub scratch_bytes: u64,
    /// Maximum known host bytes live in any pipeline phase.
    pub host_bytes: u64,
    /// Peak page graph payload bytes.
    pub gpu_bytes: u64,
    /// Peak transfer staging bytes.
    pub transfer_staging_bytes: u64,
    /// Maximum contour collection and traversal bytes.
    pub contour_scratch_bytes: u64,
    /// Maximum contour ring result bytes.
    pub contour_result_bytes: u64,
    /// Checked sum of all known payload-category maxima.
    pub total_known_payload_bytes: u64,
}

impl ObjectMarkerOutOfCorePayloadEstimate {
    pub(crate) fn maximum_across_routes(
        self,
        other: Self,
    ) -> Result<Self, ObjectMarkerOutOfCoreSessionError> {
        let mut estimate = Self {
            scratch_bytes: self.scratch_bytes.max(other.scratch_bytes),
            host_bytes: self.host_bytes.max(other.host_bytes),
            gpu_bytes: self.gpu_bytes.max(other.gpu_bytes),
            transfer_staging_bytes: self
                .transfer_staging_bytes
                .max(other.transfer_staging_bytes),
            contour_scratch_bytes: self.contour_scratch_bytes.max(other.contour_scratch_bytes),
            contour_result_bytes: self.contour_result_bytes.max(other.contour_result_bytes),
            total_known_payload_bytes: 0,
        };
        estimate.total_known_payload_bytes = [
            estimate.scratch_bytes,
            estimate.host_bytes,
            estimate.gpu_bytes,
            estimate.transfer_staging_bytes,
            estimate.contour_scratch_bytes,
            estimate.contour_result_bytes,
        ]
        .into_iter()
        .try_fold(0_u64, u64::checked_add)
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        Ok(estimate)
    }
}

/// Observable phase of the out-of-core session worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectMarkerOutOfCorePhase {
    /// Thresholding and cleanup opening.
    ThresholdAndOpening,
    /// Exact distance transform.
    Distance,
    /// Gaussian smoothing and local peaks.
    GaussianAndPeaks,
    /// Foreground connected components.
    Components,
    /// Missing component markers are selected.
    MarkerFallback,
    /// Marker connected components are assigned canonical IDs.
    MarkerComponents,
    /// Initial watershed labels are assembled from prepared planes.
    WatershedInitialization,
    /// Watershed generations are advanced until convergence.
    Watershed,
    /// Final label pages and contour rings are committed.
    LabelOutput,
}

/// A pollable worker event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectMarkerOutOfCoreEvent {
    /// Current coalesced phase progress.
    Progress {
        /// Active pipeline stage.
        phase: ObjectMarkerOutOfCorePhase,
        /// Completed page count in that stage.
        completed_pages: u64,
        /// Total page count, or a conservative upper bound until watershed converges.
        total_pages: u64,
    },
    /// The transaction has been committed.
    Complete {
        /// Number of label pages committed to the sink.
        label_pages: u64,
        /// Number of contour rings committed to the sink.
        contour_rings: u64,
    },
}

/// Preflight, worker, source, sink, algorithm, and cancellation failures.
#[derive(Debug)]
pub enum ObjectMarkerOutOfCoreSessionError {
    /// The graph resources or frame descriptor do not satisfy the output contract.
    InvalidGraph,
    /// The input format or page shape is unsupported.
    InvalidInput,
    /// A logical quota is below the checked complete-pipeline estimate.
    BudgetExceeded {
        /// Rejected quota category.
        kind: ObjectMarkerOutOfCoreBudgetKind,
        /// Checked required bytes.
        required_bytes: u64,
        /// Configured maximum bytes.
        maximum_bytes: u64,
    },
    /// Another worker already holds reservations that leave insufficient shared capacity.
    SharedResourceBudgetExceeded {
        /// Configured shared logical payload maximum.
        maximum_bytes: u64,
        /// Bytes already reserved by workers sharing the handle.
        reserved_bytes: u64,
        /// This session's checked known-payload estimate.
        requested_bytes: u64,
    },
    /// Checked payload arithmetic overflowed.
    ArithmeticOverflow,
    /// A checked host allocation could not be reserved.
    AllocationFailure {
        /// Number of host bytes requested by the failed allocation.
        requested_bytes: u64,
    },
    /// The scratch path is not an existing writable directory.
    ScratchDirectoryUnavailable,
    /// Reading a source page failed.
    SourceIo {
        /// Index of the source page whose read failed.
        page_index: u64,
        /// Underlying source I/O error.
        source: io::Error,
    },
    /// A source page returned fewer or more bytes than required.
    IncompleteSourcePage {
        /// Index of the source page with an unexpected byte count.
        page_index: u64,
        /// Number of bytes required by the page descriptor.
        expected_bytes: usize,
        /// Number of bytes returned by the source.
        actual_bytes: usize,
    },
    /// Source, GPU backend, or sink execution failed.
    Execution(String),
    /// The paged watershed failed with a typed algorithm, storage, or backend error.
    Watershed(Box<ObjectWatershedPagedSessionError>),
    /// A transactional sink operation failed.
    SinkIo {
        /// Worker phase in which the sink operation failed.
        phase: ObjectMarkerOutOfCorePhase,
        /// Underlying sink I/O error.
        source: io::Error,
    },
    /// Aborting a failed transaction also failed.
    SinkAbortFailed {
        /// Original failure that caused the transaction to abort.
        primary: Box<Self>,
        /// I/O error returned while aborting the transaction.
        abort: io::Error,
    },
    /// Cancellation was observed before output publication.
    Cancelled,
    /// A worker callback panicked in unwind mode.
    WorkerPanicked {
        /// Worker phase active when the callback panicked.
        phase: ObjectMarkerOutOfCorePhase,
    },
    /// The worker stopped without sending its terminal result.
    WorkerDisconnected,
    /// A normal graph-session operation is unavailable in this OOC mode.
    UnsupportedSessionOperation,
}

impl fmt::Display for ObjectMarkerOutOfCoreSessionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGraph => formatter.write_str("invalid Object Marker graph contract"),
            Self::InvalidInput => {
                formatter.write_str("invalid Object Marker input extent or format")
            }
            Self::BudgetExceeded {
                kind,
                required_bytes,
                maximum_bytes,
            } => write!(
                formatter,
                "Object Marker {kind:?} needs {required_bytes} bytes; quota is {maximum_bytes}"
            ),
            Self::SharedResourceBudgetExceeded {
                maximum_bytes,
                reserved_bytes,
                requested_bytes,
            } => write!(
                formatter,
                "Object Marker shared resource budget has {reserved_bytes} of {maximum_bytes} bytes reserved; another {requested_bytes} bytes are required"
            ),
            Self::ArithmeticOverflow => {
                formatter.write_str("Object Marker payload estimate overflowed")
            }
            Self::AllocationFailure { requested_bytes } => write!(
                formatter,
                "Object Marker could not reserve {requested_bytes} host bytes"
            ),
            Self::ScratchDirectoryUnavailable => {
                formatter.write_str("Object Marker scratch directory is unavailable")
            }
            Self::SourceIo { page_index, source } => write!(
                formatter,
                "Object Marker source page {page_index} failed: {source}"
            ),
            Self::IncompleteSourcePage {
                page_index,
                expected_bytes,
                actual_bytes,
            } => write!(
                formatter,
                "Object Marker source page {page_index} was incomplete: received {actual_bytes} of {expected_bytes} bytes"
            ),
            Self::Execution(message) => {
                write!(formatter, "Object Marker execution failed: {message}")
            }
            Self::Watershed(error) => write!(formatter, "Object Marker watershed failed: {error}"),
            Self::SinkIo { phase, source } => {
                write!(formatter, "Object Marker sink {phase:?} failed: {source}")
            }
            Self::SinkAbortFailed { primary, abort } => {
                write!(formatter, "{primary}; sink abort also failed: {abort}")
            }
            Self::Cancelled => formatter.write_str("Object Marker OOC session was cancelled"),
            Self::WorkerPanicked { phase } => {
                write!(formatter, "Object Marker worker panicked during {phase:?}")
            }
            Self::WorkerDisconnected => {
                formatter.write_str("Object Marker worker stopped without a result")
            }
            Self::UnsupportedSessionOperation => formatter.write_str(
                "this GraphSession operation is unavailable in out-of-core Object Marker mode",
            ),
        }
    }
}

impl Error for ObjectMarkerOutOfCoreSessionError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::SourceIo { source, .. } | Self::SinkIo { source, .. } => Some(source),
            Self::SinkAbortFailed { primary, .. } => Some(primary.as_ref()),
            Self::Watershed(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}

fn should_use_resident_jacobi(
    pixel_count: u64,
    foreground_pixel_count: u64,
    foreground_component_count: u64,
) -> bool {
    const FULL_HD_PIXEL_COUNT: u64 = 2_073_600;
    const FOUR_K_PIXEL_COUNT: u64 = 8_294_400;

    if pixel_count < 57_600
        || foreground_pixel_count == 0
        || foreground_pixel_count > pixel_count
        || foreground_component_count == 0
    {
        return false;
    }

    let within_dense_resident_extent = pixel_count <= FOUR_K_PIXEL_COUNT;
    let within_medium_resident_extent = pixel_count <= FOUR_K_PIXEL_COUNT;
    let within_large_sparse_resident_extent = pixel_count <= FOUR_K_PIXEL_COUNT;
    let dense_single_component = within_dense_resident_extent
        && foreground_component_count == 1
        && foreground_pixel_count >= pixel_count.saturating_mul(4).div_ceil(5);
    let medium_density_single_component = within_medium_resident_extent
        && foreground_component_count == 1
        && foreground_pixel_count >= pixel_count.div_ceil(5)
        && foreground_pixel_count < pixel_count.saturating_mul(4).div_ceil(5);
    let large_sparse_few_components = pixel_count >= FULL_HD_PIXEL_COUNT
        && within_large_sparse_resident_extent
        && foreground_component_count <= 2
        && foreground_pixel_count >= pixel_count.div_ceil(100)
        && foreground_pixel_count < pixel_count.div_ceil(5);

    dense_single_component || medium_density_single_component || large_sparse_few_components
}

fn resident_repeat_group_chunks(
    pixel_count: u64,
    foreground_pixel_count: u64,
    foreground_component_count: u64,
) -> u32 {
    const FULL_HD_PIXEL_COUNT: u64 = 2_073_600;
    let measured_large_sparse_class = pixel_count == FULL_HD_PIXEL_COUNT
        && foreground_component_count <= 2
        && foreground_pixel_count >= pixel_count.div_ceil(100)
        && foreground_pixel_count < pixel_count.div_ceil(5);
    if measured_large_sparse_class { 1 } else { 4 }
}

impl From<ObjectWatershedPagedSessionError> for ObjectMarkerOutOfCoreSessionError {
    fn from(error: ObjectWatershedPagedSessionError) -> Self {
        Self::Watershed(Box::new(error))
    }
}

pub(crate) struct ObjectMarkerOutOfCoreWorker {
    cancellation: CancellationToken,
    progress: Arc<WorkerProgress>,
    result_receiver: Option<Receiver<Result<(u64, u64), ObjectMarkerOutOfCoreSessionError>>>,
    worker: Option<JoinHandle<()>>,
}

pub(crate) struct ObjectMarkerOutOfCoreJob {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: PixelFormat,
    pub(crate) descriptor: FrameDesc,
    pub(crate) config: ObjectMarkerConfig,
    pub(crate) output: ObjectMarkerOutput,
    pub(crate) options: ObjectMarkerOutOfCoreOptions,
    pub(crate) estimate: ObjectMarkerOutOfCorePayloadEstimate,
    pub(crate) resident_estimate: Option<ObjectMarkerOutOfCorePayloadEstimate>,
    pub(crate) watershed_solver: ObjectMarkerOutOfCoreWatershedSolver,
    pub(crate) auto_hybrid_enabled: bool,
    #[cfg(feature = "internal-candidate-tests")]
    pub(crate) test_injections: ObjectMarkerOutOfCoreTestInjections,
}

#[cfg(feature = "internal-candidate-tests")]
#[derive(Clone, Copy, Default)]
pub(crate) struct ObjectMarkerOutOfCoreTestInjections {
    pub(crate) readback_failure: bool,
    pub(crate) submit_failure: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ObjectMarkerOutOfCoreWatershedSolver {
    Jacobi,
    #[cfg(feature = "internal-candidate-tests")]
    LayeredFrontierCandidate,
    #[cfg(feature = "internal-candidate-tests")]
    ResidentJacobiCandidate {
        chunks_per_submission: u32,
        temporal_steps: u32,
    },
    #[cfg(feature = "internal-candidate-tests")]
    FullFrameHybridCandidate,
    #[cfg(feature = "internal-candidate-tests")]
    FullFrameHybridCandidateReadbackFailure,
}

struct WorkerProgress {
    snapshot: Mutex<ObjectMarkerOutOfCoreEvent>,
}

impl WorkerProgress {
    fn set(&self, phase: ObjectMarkerOutOfCorePhase, completed: u64, total: u64) {
        *self
            .snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            ObjectMarkerOutOfCoreEvent::Progress {
                phase,
                completed_pages: completed,
                total_pages: total,
            };
    }

    fn snapshot(&self) -> ObjectMarkerOutOfCoreEvent {
        *self
            .snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn phase(&self) -> ObjectMarkerOutOfCorePhase {
        match self.snapshot() {
            ObjectMarkerOutOfCoreEvent::Progress { phase, .. } => phase,
            ObjectMarkerOutOfCoreEvent::Complete { .. } => ObjectMarkerOutOfCorePhase::LabelOutput,
        }
    }

    fn complete_current_phase(&self) {
        let mut snapshot = self
            .snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let ObjectMarkerOutOfCoreEvent::Progress {
            completed_pages,
            total_pages,
            ..
        } = &mut *snapshot
        {
            *completed_pages = *total_pages;
        }
    }

    fn transition_to(&self, phase: ObjectMarkerOutOfCorePhase, total_pages: u64) {
        if self.phase() != phase {
            self.complete_current_phase();
            self.set(phase, 0, total_pages);
        }
    }
}

fn update_prepared_stage_progress(
    progress: &WorkerProgress,
    stage: PreparedMarkerPhase,
    total_pages: u64,
) {
    let phase = match stage {
        PreparedMarkerPhase::ThresholdAndOpening => ObjectMarkerOutOfCorePhase::ThresholdAndOpening,
        PreparedMarkerPhase::Distance => ObjectMarkerOutOfCorePhase::Distance,
        PreparedMarkerPhase::GaussianAndPeaks => ObjectMarkerOutOfCorePhase::GaussianAndPeaks,
        PreparedMarkerPhase::Components => ObjectMarkerOutOfCorePhase::Components,
        PreparedMarkerPhase::MarkerFallback => ObjectMarkerOutOfCorePhase::MarkerFallback,
        PreparedMarkerPhase::MarkerComponents => ObjectMarkerOutOfCorePhase::MarkerComponents,
        PreparedMarkerPhase::WatershedInitialization => {
            ObjectMarkerOutOfCorePhase::WatershedInitialization
        }
    };
    progress.transition_to(phase, total_pages);
}

impl ObjectMarkerOutOfCoreWorker {
    pub(crate) fn estimate(
        width: u32,
        height: u32,
        format: PixelFormat,
        config: ObjectMarkerConfig,
        include_contours: bool,
        options: &ObjectMarkerOutOfCoreOptions,
    ) -> Result<ObjectMarkerOutOfCorePayloadEstimate, ObjectMarkerOutOfCoreSessionError> {
        if width == 0
            || height == 0
            || options.page_width == 0
            || options.page_height == 0
            || !options.scratch_directory.is_dir()
        {
            return Err(if !options.scratch_directory.is_dir() {
                ObjectMarkerOutOfCoreSessionError::ScratchDirectoryUnavailable
            } else {
                ObjectMarkerOutOfCoreSessionError::InvalidInput
            });
        }
        let prepared = estimate_prepared_marker_inputs(
            width,
            height,
            options.page_width,
            options.page_height,
            format,
            config,
        )
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
        let pixels = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        let (gpu_page_width, gpu_page_height) = configured_page_shape(
            width,
            height,
            options
                .watershed_page_shape
                .map(|shape| (shape.width, shape.height)),
        )
        .ok_or(ObjectMarkerOutOfCoreSessionError::InvalidInput)?;
        let uses_resident_generations = gpu_page_width >= width && gpu_page_height >= height;
        let generation_bytes = pixels
            .checked_mul(8)
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        let watershed_scratch = if uses_resident_generations {
            0
        } else {
            generation_bytes
        };
        let scratch_bytes = prepared
            .scratch_bytes
            .checked_add(watershed_scratch)
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        let prep_overlap_working = prepared.page_working_bytes;
        let gpu_bytes = crate::watershed_page_session::known_page_gpu_payload_bytes(
            gpu_page_width,
            gpu_page_height,
        )
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
        let halo_width = u64::from(gpu_page_width)
            .checked_add(2)
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        let halo_height = u64::from(gpu_page_height)
            .checked_add(2)
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        let page_input_bytes = halo_width
            .checked_mul(halo_height)
            .and_then(|count| count.checked_mul(4))
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        let page_output_bytes = u64::from(gpu_page_width)
            .checked_mul(u64::from(gpu_page_height))
            .and_then(|count| count.checked_mul(4))
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        let watershed_page_host_bytes = page_input_bytes
            .checked_mul(3)
            .and_then(|bytes| {
                page_output_bytes
                    .checked_mul(3)
                    .and_then(|outputs| bytes.checked_add(outputs))
            })
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        let watershed_host_bytes = if uses_resident_generations {
            watershed_page_host_bytes
                .checked_add(generation_bytes)
                .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?
        } else {
            watershed_page_host_bytes
        };
        let host_bytes = prep_overlap_working.max(watershed_host_bytes);
        let transfer_staging_bytes = page_input_bytes
            .checked_add(page_output_bytes)
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        let output_page_pixels = u64::from(width.min(options.page_width))
            .checked_mul(u64::from(height.min(options.page_height)))
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        let output_halo_pixels = u64::from(width.min(options.page_width).saturating_add(2))
            .checked_mul(u64::from(height.min(options.page_height).saturating_add(2)))
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        let output_page_records = output_page_pixels
            .checked_mul(4)
            .and_then(|count| count.checked_mul(std::mem::size_of::<ContourEdgeRecord>() as u64))
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        let (contour_scratch_bytes, single_ring_host_bytes, contour_result_bytes) =
            if include_contours {
                let maximum_edges = pixels
                    .checked_mul(4)
                    .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
                let page_count = page_count(width, height, options.page_width, options.page_height);
                let record_bytes = maximum_edges
                    .checked_mul(std::mem::size_of::<ContourEdgeRecord>() as u64)
                    .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
                let visited_bytes = maximum_edges
                    .checked_mul(std::mem::size_of::<bool>() as u64)
                    .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
                let lookup_record_bytes = (std::mem::size_of::<ContourEdgeIdentity>()
                    + std::mem::size_of::<usize>())
                    as u64;
                let lookup_bytes = maximum_edges
                    .checked_mul(lookup_record_bytes)
                    .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
                let coverage_bytes = page_count
                    .checked_mul(std::mem::size_of::<bool>() as u64)
                    .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
                let scratch = record_bytes
                    .checked_add(visited_bytes)
                    .and_then(|v| v.checked_add(lookup_bytes))
                    .and_then(|v| v.checked_add(coverage_bytes))
                    .and_then(|v| v.checked_add(output_page_records))
                    .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
                let ring_header_bytes = std::mem::size_of::<StitchedContourRing>() as u64;
                let point_bytes =
                    std::mem::size_of::<fluxen_algorithms::StitchedContourPoint>() as u64;
                let (single_ring_host_bytes, result_bytes) =
                    contour_output_memory_bounds(maximum_edges, ring_header_bytes, point_bytes)?;
                (scratch, single_ring_host_bytes, result_bytes)
            } else {
                (0, 0, 0)
            };
        let contour_page_host_bytes = if include_contours {
            output_page_pixels
                .checked_mul(4)
                .and_then(|bytes| {
                    output_halo_pixels
                        .checked_mul(4)
                        .and_then(|halo| bytes.checked_add(halo))
                })
                .and_then(|bytes| bytes.checked_add(contour_scratch_bytes))
                .and_then(|bytes| bytes.checked_add(single_ring_host_bytes))
                .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?
        } else {
            0
        };
        let host_bytes = host_bytes.max(contour_page_host_bytes);
        let estimate = ObjectMarkerOutOfCorePayloadEstimate {
            scratch_bytes,
            host_bytes,
            gpu_bytes,
            transfer_staging_bytes,
            contour_scratch_bytes,
            contour_result_bytes,
            total_known_payload_bytes: [
                scratch_bytes,
                host_bytes,
                gpu_bytes,
                transfer_staging_bytes,
                contour_scratch_bytes,
                contour_result_bytes,
            ]
            .into_iter()
            .try_fold(0_u64, u64::checked_add)
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?,
        };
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

    #[cfg(feature = "internal-candidate-tests")]
    pub(crate) fn estimate_frontier_candidate(
        width: u32,
        height: u32,
        options: &ObjectMarkerOutOfCoreOptions,
        mut estimate: ObjectMarkerOutOfCorePayloadEstimate,
    ) -> Result<ObjectMarkerOutOfCorePayloadEstimate, ObjectMarkerOutOfCoreSessionError> {
        let pixels = u64::from(width)
            .checked_mul(u64::from(height))
            .filter(|pixels| *pixels > 0 && *pixels <= u64::from(u32::MAX))
            .ok_or(ObjectMarkerOutOfCoreSessionError::InvalidInput)?;
        let jacobi_scratch = pixels
            .checked_mul(8)
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        let frontier_scratch = pixels
            .checked_mul(12)
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        estimate.scratch_bytes = estimate
            .scratch_bytes
            .checked_sub(jacobi_scratch)
            .and_then(|bytes| bytes.checked_add(frontier_scratch))
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;

        let (page_width, page_height) = configured_page_shape(
            width,
            height,
            options
                .watershed_page_shape
                .map(|shape| (shape.width, shape.height)),
        )
        .ok_or(ObjectMarkerOutOfCoreSessionError::InvalidInput)?;
        let stacked_input_bytes = u64::from(page_width)
            .checked_add(2)
            .and_then(|width| {
                u64::from(page_height)
                    .checked_add(2)
                    .and_then(|height| height.checked_mul(2))
                    .and_then(|height| width.checked_mul(height))
            })
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        let interleaved_output_bytes = u64::from(page_width)
            .checked_mul(u64::from(page_height))
            .and_then(|pixels| pixels.checked_mul(8))
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        let frontier_host_bytes = crate::watershed_page_session::frontier_page_host_payload_bytes(
            width,
            height,
            page_width,
            page_height,
        )
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
        estimate.host_bytes = estimate.host_bytes.max(frontier_host_bytes);
        estimate.gpu_bytes = crate::watershed_page_session::known_frontier_page_gpu_payload_bytes(
            page_width,
            page_height,
        )
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
        estimate.transfer_staging_bytes = stacked_input_bytes
            .checked_add(interleaved_output_bytes)
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        estimate.total_known_payload_bytes = [
            estimate.scratch_bytes,
            estimate.host_bytes,
            estimate.gpu_bytes,
            estimate.transfer_staging_bytes,
            estimate.contour_scratch_bytes,
            estimate.contour_result_bytes,
        ]
        .into_iter()
        .try_fold(0_u64, u64::checked_add)
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;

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

    pub(crate) fn estimate_resident_candidate(
        width: u32,
        height: u32,
        options: &ObjectMarkerOutOfCoreOptions,
        mut estimate: ObjectMarkerOutOfCorePayloadEstimate,
        chunks_per_submission: u32,
        temporal_steps: u32,
    ) -> Result<ObjectMarkerOutOfCorePayloadEstimate, ObjectMarkerOutOfCoreSessionError> {
        let pixels = u64::from(width)
            .checked_mul(u64::from(height))
            .filter(|pixels| *pixels > 0 && *pixels <= u64::from(u32::MAX))
            .ok_or(ObjectMarkerOutOfCoreSessionError::InvalidInput)?;
        let labels_bytes = pixels
            .checked_add(1)
            .and_then(|words| words.checked_mul(4))
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        let (_output, plan) =
            resident_candidate_plan(width, height, chunks_per_submission, temporal_steps)?;
        let gpu_estimate = plan
            .known_payload_estimate()
            .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
        estimate.gpu_bytes = gpu_estimate.total_bytes;
        estimate.host_bytes = estimate.host_bytes.max(
            pixels
                .checked_mul(28)
                .and_then(|bytes| bytes.checked_add(4096))
                .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?,
        );
        estimate.transfer_staging_bytes = pixels
            .checked_mul(16)
            .and_then(|bytes| bytes.checked_add(16))
            .max(Some(labels_bytes))
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        estimate.total_known_payload_bytes = [
            estimate.scratch_bytes,
            estimate.host_bytes,
            estimate.gpu_bytes,
            estimate.transfer_staging_bytes,
            estimate.contour_scratch_bytes,
            estimate.contour_result_bytes,
        ]
        .into_iter()
        .try_fold(0_u64, u64::checked_add)
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;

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

    pub(crate) fn spawn<S, K>(
        mut source: S,
        mut sink: K,
        job: ObjectMarkerOutOfCoreJob,
        reservation: Option<ObjectMarkerOutOfCoreResourceReservation>,
    ) -> Result<Self, ObjectMarkerOutOfCoreSessionError>
    where
        S: ObjectMarkerOutOfCorePageSource,
        K: ObjectMarkerOutOfCoreResultSink,
    {
        let ObjectMarkerOutOfCoreJob {
            width,
            height,
            format,
            descriptor,
            config,
            output,
            options,
            estimate,
            resident_estimate,
            watershed_solver,
            auto_hybrid_enabled,
            #[cfg(feature = "internal-candidate-tests")]
            test_injections,
        } = job;
        let cancellation = CancellationToken::new();
        let worker_cancellation = cancellation.clone();
        let progress = Arc::new(WorkerProgress {
            snapshot: Mutex::new(ObjectMarkerOutOfCoreEvent::Progress {
                phase: ObjectMarkerOutOfCorePhase::ThresholdAndOpening,
                completed_pages: 0,
                total_pages: page_count(width, height, options.page_width, options.page_height),
            }),
        });
        let worker_progress = progress.clone();
        let (result_sender, result_receiver) = sync_channel(1);
        let (ready_sender, ready_receiver) = sync_channel(1);
        let worker = thread::Builder::new()
            .name("motionforge-object-marker-ooc".into())
            .spawn(move || {
                let _resource_reservation = reservation;
                let backend = match WgpuBackend::new() {
                    Ok(backend) => backend,
                    Err(error) => {
                        let message = error.to_string();
                        let _ = ready_sender
                            .send(Err(ObjectMarkerOutOfCoreSessionError::Execution(message)));
                        return;
                    }
                };
                #[cfg(feature = "internal-candidate-tests")]
                let mut backend = backend;
                #[cfg(feature = "internal-candidate-tests")]
                if test_injections.submit_failure {
                    backend.fail_next_submit_for_test();
                }
                let Some((probe_page_width, probe_page_height)) = configured_page_shape(
                    width,
                    height,
                    options
                        .watershed_page_shape
                        .map(|shape| (shape.width, shape.height)),
                ) else {
                    let _ = ready_sender.send(Err(ObjectMarkerOutOfCoreSessionError::InvalidInput));
                    return;
                };
                let page_preflight = match watershed_solver {
                    ObjectMarkerOutOfCoreWatershedSolver::Jacobi => {
                        preflight_object_marker_page_graph(
                            probe_page_width,
                            probe_page_height,
                            &backend,
                        )
                    }
                    #[cfg(feature = "internal-candidate-tests")]
                    ObjectMarkerOutOfCoreWatershedSolver::LayeredFrontierCandidate => {
                        preflight_object_marker_frontier_page_graph(
                            probe_page_width,
                            probe_page_height,
                            &backend,
                        )
                    }
                    #[cfg(feature = "internal-candidate-tests")]
                    ObjectMarkerOutOfCoreWatershedSolver::ResidentJacobiCandidate { .. } => Ok(()),
                    #[cfg(feature = "internal-candidate-tests")]
                    ObjectMarkerOutOfCoreWatershedSolver::FullFrameHybridCandidate
                    | ObjectMarkerOutOfCoreWatershedSolver::FullFrameHybridCandidateReadbackFailure => Ok(()),
                };
                if let Err(error) = page_preflight {
                    let _ = ready_sender.send(Err(ObjectMarkerOutOfCoreSessionError::from(error)));
                    return;
                }
                if ready_sender.send(Ok(())).is_err() {
                    return;
                }
                let result = catch_unwind(AssertUnwindSafe(|| {
                    run_pipeline(
                        backend,
                        &mut source,
                        &mut sink,
                        ObjectMarkerOutOfCoreJob {
                            width,
                            height,
                            format,
                            descriptor,
                            config,
                            output,
                            options,
                            estimate,
                            resident_estimate,
                            watershed_solver,
                            auto_hybrid_enabled,
                            #[cfg(feature = "internal-candidate-tests")]
                            test_injections,
                        },
                        None,
                        &worker_cancellation,
                        &worker_progress,
                    )
                }));
                let terminal = match result {
                    Ok(result) => result,
                    Err(_) => Err(ObjectMarkerOutOfCoreSessionError::WorkerPanicked {
                        phase: worker_progress.phase(),
                    }),
                };
                let _ = result_sender.send(terminal);
            })
            .map_err(|error| {
                ObjectMarkerOutOfCoreSessionError::Execution(format!(
                    "could not create Object Marker worker: {error}"
                ))
            })?;
        match ready_receiver.recv() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                let _ = worker.join();
                return Err(error);
            }
            Err(_) => {
                let _ = worker.join();
                return Err(ObjectMarkerOutOfCoreSessionError::WorkerDisconnected);
            }
        }
        Ok(Self {
            cancellation,
            progress,
            result_receiver: Some(result_receiver),
            worker: Some(worker),
        })
    }

    pub(crate) fn cancel(&self) {
        self.cancellation.cancel();
    }

    pub(crate) fn is_pending(&self) -> bool {
        self.result_receiver.is_some()
    }

    pub(crate) fn poll(
        &mut self,
    ) -> Result<Option<ObjectMarkerOutOfCoreEvent>, ObjectMarkerOutOfCoreSessionError> {
        let Some(receiver) = self.result_receiver.as_ref() else {
            return Ok(None);
        };
        match receiver.try_recv() {
            Ok(terminal) => {
                self.join_worker();
                self.result_receiver = None;
                terminal.map(|(label_pages, contour_rings)| {
                    Some(ObjectMarkerOutOfCoreEvent::Complete {
                        label_pages,
                        contour_rings,
                    })
                })
            }
            Err(TryRecvError::Empty) => Ok(Some(self.progress.snapshot())),
            Err(TryRecvError::Disconnected) => {
                self.join_worker();
                self.result_receiver = None;
                Err(ObjectMarkerOutOfCoreSessionError::WorkerDisconnected)
            }
        }
    }

    fn join_worker(&mut self) {
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Drop for ObjectMarkerOutOfCoreWorker {
    fn drop(&mut self) {
        self.cancellation.cancel();
        drop(self.result_receiver.take());
        self.join_worker();
    }
}

struct SinkTransaction<'a, S: ObjectMarkerOutOfCoreResultSink> {
    sink: &'a mut S,
    active: bool,
}

impl<'a, S: ObjectMarkerOutOfCoreResultSink> SinkTransaction<'a, S> {
    fn begin(
        sink: &'a mut S,
        extent: Extent,
        page_count: u64,
    ) -> Result<Self, ObjectMarkerOutOfCoreSessionError> {
        sink.begin(extent, page_count).map_err(|source| {
            ObjectMarkerOutOfCoreSessionError::SinkIo {
                phase: ObjectMarkerOutOfCorePhase::LabelOutput,
                source,
            }
        })?;
        Ok(Self { sink, active: true })
    }

    fn abort(
        mut self,
        primary: ObjectMarkerOutOfCoreSessionError,
    ) -> ObjectMarkerOutOfCoreSessionError {
        self.active = false;
        match abort_sink(self.sink) {
            Ok(()) => primary,
            Err(abort) => ObjectMarkerOutOfCoreSessionError::SinkAbortFailed {
                primary: Box::new(primary),
                abort,
            },
        }
    }

    fn commit(mut self) -> Result<(), ObjectMarkerOutOfCoreSessionError> {
        match self.sink.commit() {
            Ok(()) => {
                self.active = false;
                Ok(())
            }
            Err(source) => {
                self.active = false;
                let primary = ObjectMarkerOutOfCoreSessionError::SinkIo {
                    phase: ObjectMarkerOutOfCorePhase::LabelOutput,
                    source,
                };
                match abort_sink(self.sink) {
                    Ok(()) => Err(primary),
                    Err(abort) => Err(ObjectMarkerOutOfCoreSessionError::SinkAbortFailed {
                        primary: Box::new(primary),
                        abort,
                    }),
                }
            }
        }
    }
}

impl<S: ObjectMarkerOutOfCoreResultSink> Drop for SinkTransaction<'_, S> {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let _ = catch_unwind(AssertUnwindSafe(|| self.sink.abort()));
        }
    }
}

fn abort_sink<S: ObjectMarkerOutOfCoreResultSink>(sink: &mut S) -> io::Result<()> {
    match catch_unwind(AssertUnwindSafe(|| sink.abort())) {
        Ok(result) => result,
        Err(_) => Err(io::Error::other("sink abort panicked")),
    }
}

struct RawSource<'a, S> {
    source: &'a mut S,
    cancellation: &'a CancellationToken,
}

impl<S: ObjectMarkerOutOfCorePageSource> ObjectMarkerOutOfCoreMaskPageSource for RawSource<'_, S> {
    fn read_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        destination: &mut [u8],
    ) -> io::Result<usize> {
        if self.cancellation.is_cancelled() {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "Object Marker source cancelled",
            ));
        }
        let actual =
            self.source
                .read_page(page_index, origin, extent, destination, self.cancellation)?;
        if actual != destination.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "incomplete raw source page: got {actual}, expected {}",
                    destination.len()
                ),
            ));
        }
        Ok(actual)
    }
}

enum OutOfCoreWatershedPager {
    Jacobi(Box<ObjectWatershedPagedSession>),
    #[cfg(feature = "internal-candidate-tests")]
    LayeredFrontierCandidate(Box<ObjectWatershedFrontierPagedSession>),
    ResidentJacobiCandidate {
        width: u32,
        height: u32,
        labels: Vec<u32>,
    },
}

fn resident_candidate_plan(
    width: u32,
    height: u32,
    chunks_per_submission: u32,
    temporal_steps: u32,
) -> Result<(fluxen_gpu::BufferId, fluxen_gpu::RenderPlan), ObjectMarkerOutOfCoreSessionError> {
    let pixel_count = u64::from(width)
        .checked_mul(u64::from(height))
        .filter(|pixels| *pixels > 0 && *pixels <= u64::from(u32::MAX))
        .ok_or(ObjectMarkerOutOfCoreSessionError::InvalidInput)?;
    let label_bytes = pixel_count
        .checked_add(1)
        .and_then(|words| words.checked_mul(4))
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    let mask_upload_bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(4))
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    graph
        .add_upload(input, vec![0; mask_upload_bytes])
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    let markers = graph
        .create_buffer(BufferDesc::new(
            label_bytes,
            BufferUsage::STORAGE | BufferUsage::COPY_DST,
        ))
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    let components = graph
        .create_buffer(BufferDesc::new(
            label_bytes,
            BufferUsage::STORAGE | BufferUsage::COPY_DST,
        ))
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    graph
        .add_buffer_upload(markers, vec![0; label_bytes as usize])
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    graph
        .add_buffer_upload(components, vec![0; label_bytes as usize])
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    #[cfg(feature = "internal-candidate-tests")]
    let labels = if temporal_steps == 1 {
        add_object_watershed_to_graph_until_converged_with_submission_group(
            &mut graph,
            input,
            markers,
            components,
            64,
            std::num::NonZeroU32::new(chunks_per_submission)
                .ok_or(ObjectMarkerOutOfCoreSessionError::InvalidInput)?,
        )
    } else {
        add_object_watershed_to_graph_until_converged_with_temporal_block(
            &mut graph,
            input,
            markers,
            components,
            64,
            std::num::NonZeroU32::new(chunks_per_submission)
                .ok_or(ObjectMarkerOutOfCoreSessionError::InvalidInput)?,
            temporal_steps,
        )
    }
    .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    #[cfg(not(feature = "internal-candidate-tests"))]
    let labels = {
        if temporal_steps != 1 {
            return Err(ObjectMarkerOutOfCoreSessionError::InvalidInput);
        }
        add_object_watershed_to_graph_until_converged_with_submission_group(
            &mut graph,
            input,
            markers,
            components,
            64,
            std::num::NonZeroU32::new(chunks_per_submission)
                .ok_or(ObjectMarkerOutOfCoreSessionError::InvalidInput)?,
        )
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?
    };
    let plan = graph
        .finish()
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    Ok((labels, plan))
}

#[allow(clippy::too_many_arguments)]
fn run_resident_jacobi_candidate(
    prepared: &mut Option<crate::object_marker_out_of_core_pipeline::PreparedMarkerInputs>,
    extent: [u32; 2],
    page_shape: [u32; 2],
    backend: WgpuBackend,
    cancellation: &CancellationToken,
    progress: &WorkerProgress,
    inject_readback_failure: bool,
    chunks_per_submission: u32,
    temporal_steps: u32,
) -> Result<Vec<u32>, ObjectMarkerOutOfCoreSessionError> {
    #[cfg(not(feature = "internal-candidate-tests"))]
    let _ = inject_readback_failure;
    let [width, height] = extent;
    let [page_width, page_height] = page_shape;
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .filter(|pixels| *pixels > 0 && *pixels <= u64::from(u32::MAX))
        .ok_or(ObjectMarkerOutOfCoreSessionError::InvalidInput)?;
    let words = usize::try_from(
        pixels
            .checked_add(1)
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?,
    )
    .map_err(|_| ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    let mut mask_bytes = vec![
        0_u8;
        usize::try_from(
            pixels
                .checked_mul(4)
                .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?
        )
        .map_err(|_| ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?
    ];
    let mut marker_words = vec![0_u32; words];
    let mut component_words = vec![0_u32; words];
    let prepared = prepared
        .as_mut()
        .expect("prepared planes remain alive until GPU upload");
    for page_y in (0..height).step_by(page_height as usize) {
        for page_x in (0..width).step_by(page_width as usize) {
            if cancellation.is_cancelled() {
                return Err(ObjectMarkerOutOfCoreSessionError::Cancelled);
            }
            let extent = [
                width.saturating_sub(page_x).min(page_width),
                height.saturating_sub(page_y).min(page_height),
            ];
            let mask = prepared
                .mask_page([page_x, page_y], extent)
                .map_err(map_prepared_error)?;
            let markers = prepared
                .marker_labels_page([page_x, page_y], extent)
                .map_err(map_prepared_error)?;
            let components = prepared
                .labels_page([page_x, page_y], extent)
                .map_err(map_prepared_error)?;
            for row in 0..extent[1] as usize {
                let global = (page_y as usize + row) * width as usize + page_x as usize;
                let page = row * extent[0] as usize;
                for column in 0..extent[0] as usize {
                    let index = global + column;
                    let offset = index * 4;
                    let value = if mask[page + column] == 0 { 0 } else { 255 };
                    mask_bytes[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
                    marker_words[index] = markers[page + column];
                    component_words[index] = components[page + column];
                }
            }
        }
    }
    let (input, label_buffer, graph) = resident_candidate_graph(
        width,
        height,
        marker_words,
        component_words,
        chunks_per_submission,
        temporal_steps,
    )?;
    let label_bytes = (pixels + 1)
        .checked_mul(4)
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    let mut session = GraphSession::new_buffer_output_stream_with_backend(
        graph,
        input,
        label_buffer,
        BufferRange::new(0, label_bytes),
        label_bytes,
        1,
        backend,
    )
    .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    let descriptor = FrameDesc {
        image: TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session
        .submit_buffer(descriptor, mask_bytes)
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    progress.transition_to(ObjectMarkerOutOfCorePhase::Watershed, 1);
    #[cfg(feature = "internal-candidate-tests")]
    if inject_readback_failure {
        session.inject_next_output_readback_failure_for_test();
    }
    let mut result = None;
    loop {
        if cancellation.is_cancelled() {
            session
                .cancel_buffer_output_stream()
                .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
        }
        match session
            .poll_buffer_page()
            .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?
        {
            Some(crate::BufferOutputStreamEvent::Page(page)) => {
                let bytes = page.bytes;
                if page.range.offset != 0 || bytes.len() as u64 != label_bytes {
                    return Err(ObjectMarkerOutOfCoreSessionError::Execution(
                        "resident watershed returned an incomplete label range".into(),
                    ));
                }
                let mut labels = Vec::with_capacity(words);
                let (chunks, remainder) = bytes.as_chunks::<4>();
                if !remainder.is_empty() {
                    return Err(ObjectMarkerOutOfCoreSessionError::Execution(
                        "resident watershed returned a non-word-aligned label range".into(),
                    ));
                }
                for chunk in chunks {
                    labels.push(u32::from_ne_bytes(*chunk));
                }
                result = Some(labels);
            }
            Some(crate::BufferOutputStreamEvent::Complete { .. }) => break,
            Some(crate::BufferOutputStreamEvent::Cancelled { .. }) => {
                return Err(ObjectMarkerOutOfCoreSessionError::Cancelled);
            }
            None => thread::yield_now(),
        }
    }
    let mut labels = result.ok_or_else(|| {
        ObjectMarkerOutOfCoreSessionError::Execution(
            "resident watershed completed without labels".into(),
        )
    })?;
    if labels.pop() != Some(0) {
        return Err(ObjectMarkerOutOfCoreSessionError::Execution(
            "resident watershed status word reported failure".into(),
        ));
    }
    Ok(labels)
}

fn resident_candidate_graph(
    width: u32,
    height: u32,
    marker_words: Vec<u32>,
    component_words: Vec<u32>,
    chunks_per_submission: u32,
    temporal_steps: u32,
) -> Result<
    (fluxen_gpu::TextureId, fluxen_gpu::BufferId, RenderGraph),
    ObjectMarkerOutOfCoreSessionError,
> {
    let pixels = u64::from(width) * u64::from(height);
    let bytes = (pixels + 1)
        .checked_mul(4)
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    let mut markers = marker_words
        .into_iter()
        .flat_map(u32::to_ne_bytes)
        .collect::<Vec<_>>();
    let mut components = component_words
        .into_iter()
        .flat_map(u32::to_ne_bytes)
        .collect::<Vec<_>>();
    markers.resize(bytes as usize, 0);
    components.resize(bytes as usize, 0);
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    let mask_upload_bytes = usize::try_from(
        u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?,
    )
    .map_err(|_| ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    graph
        .add_upload(input, vec![0; mask_upload_bytes])
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    let marker_buffer = graph
        .create_buffer(BufferDesc::new(
            bytes,
            BufferUsage::STORAGE | BufferUsage::COPY_DST,
        ))
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    let component_buffer = graph
        .create_buffer(BufferDesc::new(
            bytes,
            BufferUsage::STORAGE | BufferUsage::COPY_DST,
        ))
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    graph
        .add_buffer_upload(marker_buffer, markers)
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    graph
        .add_buffer_upload(component_buffer, components)
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    let repeat_group = std::num::NonZeroU32::new(chunks_per_submission)
        .ok_or(ObjectMarkerOutOfCoreSessionError::InvalidInput)?;
    #[cfg(feature = "internal-candidate-tests")]
    let labels = if temporal_steps == 1 {
        add_object_watershed_to_graph_until_converged_with_submission_group(
            &mut graph,
            input,
            marker_buffer,
            component_buffer,
            64,
            repeat_group,
        )
    } else {
        add_object_watershed_to_graph_until_converged_with_temporal_block(
            &mut graph,
            input,
            marker_buffer,
            component_buffer,
            64,
            repeat_group,
            temporal_steps,
        )
    }
    .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    #[cfg(not(feature = "internal-candidate-tests"))]
    let labels = {
        if temporal_steps != 1 {
            return Err(ObjectMarkerOutOfCoreSessionError::InvalidInput);
        }
        add_object_watershed_to_graph_until_converged_with_submission_group(
            &mut graph,
            input,
            marker_buffer,
            component_buffer,
            64,
            repeat_group,
        )
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?
    };
    Ok((input, labels, graph))
}

impl OutOfCoreWatershedPager {
    #[cfg(feature = "internal-candidate-tests")]
    fn inject_next_page_readback_failure_for_test(&mut self) {
        match self {
            Self::Jacobi(pager) => pager.inject_next_page_readback_failure_for_test(),
            Self::LayeredFrontierCandidate(pager) => {
                pager.inject_next_page_readback_failure_for_test()
            }
            Self::ResidentJacobiCandidate { .. } => {}
        }
    }

    fn poll(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<Vec<u32>>, ObjectWatershedPagedSessionError> {
        match self {
            Self::Jacobi(pager) => pager.poll(cancellation),
            #[cfg(feature = "internal-candidate-tests")]
            Self::LayeredFrontierCandidate(pager) => pager.poll(cancellation),
            Self::ResidentJacobiCandidate { .. } => Ok(None),
        }
    }

    fn is_converged(&self) -> bool {
        match self {
            Self::Jacobi(pager) => pager.is_converged(),
            #[cfg(feature = "internal-candidate-tests")]
            Self::LayeredFrontierCandidate(pager) => pager.is_converged(),
            Self::ResidentJacobiCandidate { .. } => true,
        }
    }

    fn page_progress_counts(&self) -> Result<(u64, u64), ObjectWatershedPagedSessionError> {
        match self {
            Self::Jacobi(pager) => pager.page_progress_counts(),
            #[cfg(feature = "internal-candidate-tests")]
            Self::LayeredFrontierCandidate(pager) => pager.page_progress_counts(),
            Self::ResidentJacobiCandidate { .. } => Ok((1, 1)),
        }
    }

    fn read_converged_boundary_page(
        &mut self,
        origin: [u32; 2],
        extent: [u32; 2],
    ) -> Result<Vec<u32>, ObjectWatershedPagedSessionError> {
        match self {
            Self::Jacobi(pager) => pager.read_converged_boundary_page(origin, extent),
            #[cfg(feature = "internal-candidate-tests")]
            Self::LayeredFrontierCandidate(pager) => {
                pager.read_converged_boundary_page(origin, extent)
            }
            Self::ResidentJacobiCandidate {
                width,
                height,
                labels,
            } => read_resident_candidate_page(labels, *width, *height, origin, extent),
        }
    }

    fn retire_converged_generations(&mut self) -> Result<(), ObjectWatershedPagedSessionError> {
        match self {
            Self::Jacobi(pager) => pager.retire_converged_generations(),
            #[cfg(feature = "internal-candidate-tests")]
            Self::LayeredFrontierCandidate(pager) => pager.retire_converged_generations(),
            Self::ResidentJacobiCandidate { labels, .. } => {
                labels.clear();
                Ok(())
            }
        }
    }
}

fn read_resident_candidate_page(
    labels: &[u32],
    width: u32,
    height: u32,
    origin: [u32; 2],
    extent: [u32; 2],
) -> Result<Vec<u32>, ObjectWatershedPagedSessionError> {
    let pixel_count = usize::try_from(u64::from(width) * u64::from(height))
        .map_err(|_| ObjectWatershedPagedSessionError::InvalidInput)?;
    let page_count = usize::try_from(u64::from(extent[0]) * u64::from(extent[1]))
        .map_err(|_| ObjectWatershedPagedSessionError::InvalidInput)?;
    let right = origin[0]
        .checked_add(extent[0])
        .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
    let bottom = origin[1]
        .checked_add(extent[1])
        .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
    if labels.len() != pixel_count || extent.contains(&0) || right > width || bottom > height {
        return Err(ObjectWatershedPagedSessionError::InvalidInput);
    }
    let mut page = Vec::new();
    page.try_reserve_exact(page_count)
        .map_err(|_| ObjectWatershedPagedSessionError::HostAllocationFailed)?;
    for row in origin[1]..bottom {
        let start = usize::try_from(u64::from(row) * u64::from(width) + u64::from(origin[0]))
            .map_err(|_| ObjectWatershedPagedSessionError::InvalidInput)?;
        let end = start
            .checked_add(extent[0] as usize)
            .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
        page.extend_from_slice(&labels[start..end]);
    }
    Ok(page)
}

fn initial_labels_page(
    prepared: &mut Option<crate::object_marker_out_of_core_pipeline::PreparedMarkerInputs>,
    origin: [u32; 2],
    extent: [u32; 2],
    cancellation: &CancellationToken,
) -> Result<Vec<u32>, ObjectWatershedPagedSessionError> {
    if cancellation.is_cancelled() {
        return Err(ObjectWatershedPagedSessionError::Cancelled);
    }
    prepared
        .as_mut()
        .expect("preprocessing files remain alive during pager initialization")
        .initial_labels_page(origin, extent)
        .map_err(|error| ObjectWatershedPagedSessionError::ScratchIo {
            operation: "read initial labels",
            source: io::Error::other(error),
        })
}

fn run_pipeline<S, K>(
    backend: WgpuBackend,
    source: &mut S,
    sink: &mut K,
    job: ObjectMarkerOutOfCoreJob,
    preopened_mask: Option<Vec<u8>>,
    cancellation: &CancellationToken,
    progress: &WorkerProgress,
) -> Result<(u64, u64), ObjectMarkerOutOfCoreSessionError>
where
    S: ObjectMarkerOutOfCorePageSource,
    K: ObjectMarkerOutOfCoreResultSink,
{
    let ObjectMarkerOutOfCoreJob {
        width,
        height,
        format,
        descriptor,
        config,
        output,
        options,
        estimate,
        resident_estimate,
        watershed_solver,
        auto_hybrid_enabled,
        #[cfg(feature = "internal-candidate-tests")]
        test_injections,
    } = job;
    #[cfg(feature = "internal-candidate-tests")]
    let inject_readback_failure = test_injections.readback_failure
        || watershed_solver
            == ObjectMarkerOutOfCoreWatershedSolver::FullFrameHybridCandidateReadbackFailure;
    #[cfg(not(feature = "internal-candidate-tests"))]
    let inject_readback_failure = false;
    #[cfg(not(feature = "internal-candidate-tests"))]
    let _ = inject_readback_failure;
    if cancellation.is_cancelled() {
        return Err(ObjectMarkerOutOfCoreSessionError::Cancelled);
    }
    #[cfg(feature = "internal-candidate-tests")]
    let force_full_frame_hybrid = matches!(
        watershed_solver,
        ObjectMarkerOutOfCoreWatershedSolver::FullFrameHybridCandidate
            | ObjectMarkerOutOfCoreWatershedSolver::FullFrameHybridCandidateReadbackFailure
    );
    #[cfg(not(feature = "internal-candidate-tests"))]
    let force_full_frame_hybrid = false;
    let auto_full_frame_hybrid = auto_hybrid_enabled
        && output.config == config
        && should_profile_full_frame_hybrid(width, height, format, config, &options);
    if force_full_frame_hybrid || auto_full_frame_hybrid {
        macro_rules! legacy_from_caller_source {
            () => {{
                return run_pipeline(
                    backend,
                    source,
                    sink,
                    ObjectMarkerOutOfCoreJob {
                        width,
                        height,
                        format,
                        descriptor,
                        config,
                        output,
                        options,
                        estimate,
                        resident_estimate,
                        watershed_solver: ObjectMarkerOutOfCoreWatershedSolver::Jacobi,
                        auto_hybrid_enabled: false,
                        #[cfg(feature = "internal-candidate-tests")]
                        test_injections: ObjectMarkerOutOfCoreTestInjections::default(),
                    },
                    None,
                    cancellation,
                    progress,
                );
            }};
        }
        let (_, _, plan) = match full_frame_candidate_plan(descriptor, output.config) {
            Ok(candidate) => candidate,
            Err(_) => legacy_from_caller_source!(),
        };
        let label_range = BufferRange::new(
            0,
            u64::from(width)
                .checked_mul(u64::from(height))
                .and_then(|pixels| pixels.checked_add(1))
                .and_then(|words| words.checked_mul(4))
                .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?,
        );
        if backend.preflight_plan_capabilities(&plan).is_err() {
            legacy_from_caller_source!();
        }
        let plan_bytes = full_frame_hybrid_gpu_peak_bytes(&plan)?;
        let raw_bytes = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        let source_page_bytes = u64::from(options.page_width.min(width))
            .checked_mul(u64::from(options.page_height.min(height)))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        let profile_workspace_bytes = if auto_full_frame_hybrid {
            full_frame_hybrid_profile_workspace_bytes(width, height)?
                .checked_add(source_page_bytes / 4)
                .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?
        } else {
            0
        };
        let host_peak = full_frame_hybrid_host_peak_bytes(
            raw_bytes,
            label_range.size,
            source_page_bytes,
            profile_workspace_bytes,
            estimate.host_bytes,
        )?;
        let gpu_peak = plan_bytes.max(estimate.gpu_bytes);
        let transfer_peak = raw_bytes
            .checked_add(label_range.size)
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?
            .max(estimate.transfer_staging_bytes);
        let aggregate_peak = estimate
            .scratch_bytes
            .checked_add(host_peak)
            .and_then(|total| total.checked_add(gpu_peak))
            .and_then(|total| total.checked_add(transfer_peak))
            .and_then(|total| total.checked_add(estimate.contour_scratch_bytes))
            .and_then(|total| total.checked_add(estimate.contour_result_bytes))
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        for (kind, required_bytes, maximum_bytes) in [
            (
                ObjectMarkerOutOfCoreBudgetKind::GpuPayload,
                gpu_peak,
                options.maximum_gpu_payload_bytes,
            ),
            (
                ObjectMarkerOutOfCoreBudgetKind::HostWorkingSet,
                host_peak,
                options.maximum_host_payload_bytes,
            ),
            (
                ObjectMarkerOutOfCoreBudgetKind::TransferStaging,
                transfer_peak,
                options.maximum_transfer_staging_bytes,
            ),
            (
                ObjectMarkerOutOfCoreBudgetKind::AggregateKnownPayload,
                aggregate_peak,
                options.maximum_total_known_payload_bytes,
            ),
        ] {
            if required_bytes > maximum_bytes {
                let _ = (kind, required_bytes, maximum_bytes);
                legacy_from_caller_source!();
            }
        }
        let hybrid_delta = aggregate_peak.saturating_sub(estimate.total_known_payload_bytes);
        let _hybrid_reservation = match options
            .shared_resource_budget
            .as_ref()
            .map(|budget| budget.reserve(hybrid_delta))
            .transpose()
        {
            Ok(reservation) => reservation,
            Err(_) => legacy_from_caller_source!(),
        };
        drop(plan);
        let (candidate_graph, candidate_input, candidate_labels) =
            match full_frame_candidate_graph(descriptor, output.config) {
                Ok(graph) => graph,
                Err(_) => legacy_from_caller_source!(),
            };
        let mut candidate_descriptor = descriptor;
        candidate_descriptor.image.usage |= TextureUsage::SAMPLED | TextureUsage::COPY_DST;
        let candidate_session = match GraphSession::new_buffer_output_stream_with_backend(
            candidate_graph,
            candidate_input,
            candidate_labels,
            label_range,
            label_range.size,
            1,
            backend,
        ) {
            Ok(session) => session,
            Err(_) => {
                let fallback_backend = WgpuBackend::new().map_err(|error| {
                    ObjectMarkerOutOfCoreSessionError::Execution(error.to_string())
                })?;
                return run_pipeline(
                    fallback_backend,
                    source,
                    sink,
                    ObjectMarkerOutOfCoreJob {
                        width,
                        height,
                        format,
                        descriptor,
                        config,
                        output,
                        options,
                        estimate,
                        resident_estimate,
                        watershed_solver: ObjectMarkerOutOfCoreWatershedSolver::Jacobi,
                        auto_hybrid_enabled: false,
                        #[cfg(feature = "internal-candidate-tests")]
                        test_injections: ObjectMarkerOutOfCoreTestInjections::default(),
                    },
                    None,
                    cancellation,
                    progress,
                );
            }
        };
        let replay = materialize_full_frame_source(
            source,
            width,
            height,
            format,
            [options.page_width, options.page_height],
            options.page_order,
            cancellation,
        )?;
        macro_rules! fallback_from_replay {
            ($bytes:expr, $mask:expr) => {{
                let fallback_mask = $mask;
                drop(_hybrid_reservation);
                let _fallback_mask_reservation = match (
                    options.shared_resource_budget.as_ref(),
                    fallback_mask.as_ref(),
                ) {
                    (Some(budget), Some(mask)) => budget.reserve(mask.len() as u64).ok(),
                    _ => None,
                };
                let fallback_mask = if options.shared_resource_budget.is_some()
                    && fallback_mask.is_some()
                    && _fallback_mask_reservation.is_none()
                {
                    None
                } else {
                    fallback_mask
                };
                let mut replay_source = ReplayFrameSource {
                    bytes: $bytes,
                    width,
                    page_width: options.page_width,
                    page_height: options.page_height,
                };
                let fallback_backend = WgpuBackend::new().map_err(|error| {
                    ObjectMarkerOutOfCoreSessionError::Execution(error.to_string())
                })?;
                return run_pipeline(
                    fallback_backend,
                    &mut replay_source,
                    sink,
                    ObjectMarkerOutOfCoreJob {
                        width,
                        height,
                        format,
                        descriptor,
                        config,
                        output,
                        options,
                        estimate,
                        resident_estimate,
                        watershed_solver: ObjectMarkerOutOfCoreWatershedSolver::Jacobi,
                        auto_hybrid_enabled: false,
                        #[cfg(feature = "internal-candidate-tests")]
                        test_injections: ObjectMarkerOutOfCoreTestInjections::default(),
                    },
                    fallback_mask,
                    cancellation,
                    progress,
                );
            }};
        }
        if auto_full_frame_hybrid {
            let profile =
                match full_frame_hybrid_profile_with_cancellation(&replay, width, height, || {
                    cancellation.is_cancelled()
                }) {
                    Ok(profile) => Some(profile),
                    Err(ObjectMarkerOutOfCoreSessionError::Cancelled) => {
                        return Err(ObjectMarkerOutOfCoreSessionError::Cancelled);
                    }
                    Err(_) => None,
                };
            let profile_class = profile.as_ref().map_or(
                FullFrameHybridProfileClass::Unknown,
                classify_full_frame_hybrid_profile_ref,
            );
            if !should_route_full_frame_hybrid_profile(profile_class, &options) {
                drop(candidate_session);
                let opened_mask = profile.and_then(|profile| profile.opened_mask);
                fallback_from_replay!(replay, opened_mask);
            }
        }
        let candidate = run_full_frame_candidate(
            FullFrameHybridExecution {
                descriptor: candidate_descriptor,
                session: candidate_session,
                inject_readback_failure,
                range: label_range,
            },
            replay.clone(),
            cancellation,
            progress,
        );
        match candidate {
            Ok(labels) => {
                let pager = OutOfCoreWatershedPager::ResidentJacobiCandidate {
                    width,
                    height,
                    labels,
                };
                return finish_candidate_output(
                    pager,
                    sink,
                    FullFrameHybridOutputContext {
                        width,
                        height,
                        output,
                        options,
                        cancellation,
                        progress,
                    },
                );
            }
            Err(FullFrameHybridFailure::Fatal(error)) => return Err(error),
            Err(FullFrameHybridFailure::Recoverable(_reason)) => {
                fallback_from_replay!(replay, None::<Vec<u8>>)
            }
        }
    }
    #[cfg(feature = "internal-candidate-tests")]
    if let ObjectMarkerOutOfCoreWatershedSolver::ResidentJacobiCandidate {
        chunks_per_submission,
        temporal_steps,
    } = watershed_solver
    {
        let (_output, plan) =
            resident_candidate_plan(width, height, chunks_per_submission, temporal_steps)?;
        let actual_gpu_bytes = plan
            .known_payload_estimate()
            .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?
            .total_bytes;
        if actual_gpu_bytes > estimate.gpu_bytes {
            return Err(ObjectMarkerOutOfCoreSessionError::BudgetExceeded {
                kind: ObjectMarkerOutOfCoreBudgetKind::GpuPayload,
                required_bytes: actual_gpu_bytes,
                maximum_bytes: estimate.gpu_bytes,
            });
        }
        backend
            .preflight_plan_capabilities(&plan)
            .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    }
    progress.set(
        ObjectMarkerOutOfCorePhase::ThresholdAndOpening,
        0,
        page_count(width, height, options.page_width, options.page_height),
    );
    let mut raw_source = RawSource {
        source,
        cancellation,
    };
    let prepared = prepare_marker_inputs_with_opened_mask(
        &mut raw_source,
        PreparedMarkerInputContext {
            width,
            height,
            format,
            config,
            options: PreparedMarkerOptions {
                page_width: options.page_width,
                page_height: options.page_height,
                page_order: options.page_order,
                scratch_directory: &options.scratch_directory,
                maximum_scratch_bytes: estimate.scratch_bytes,
                maximum_page_working_bytes: estimate.host_bytes,
                scratch_io_counts: options.scratch_io_counts.clone(),
            },
            opened_mask: preopened_mask,
        },
        |stage| {
            update_prepared_stage_progress(
                progress,
                stage,
                page_count(width, height, options.page_width, options.page_height),
            );
            cancellation.is_cancelled()
        },
    )
    .map_err(map_prepared_error)?;
    let mut resident_route_reservation = None;
    let prepared_features = prepared.resident_watershed_features();
    let resident_repeat_chunks = resident_repeat_group_chunks(
        u64::from(width) * u64::from(height),
        prepared_features.0,
        prepared_features.1,
    );
    let use_resident_jacobi = if watershed_solver == ObjectMarkerOutOfCoreWatershedSolver::Jacobi {
        let pixel_count = u64::from(width) * u64::from(height);
        let candidate = resident_estimate.filter(|_| {
            should_use_resident_jacobi(pixel_count, prepared_features.0, prepared_features.1)
        });
        candidate.is_some_and(|candidate_estimate| {
            let Ok((_, plan)) = resident_candidate_plan(width, height, resident_repeat_chunks, 1)
            else {
                return false;
            };
            let Ok(actual_gpu_bytes) = plan
                .known_payload_estimate()
                .map(|estimate| estimate.total_bytes)
            else {
                return false;
            };
            if actual_gpu_bytes > candidate_estimate.gpu_bytes
                || backend.preflight_plan_capabilities(&plan).is_err()
            {
                return false;
            }
            let additional_reservation = candidate_estimate
                .total_known_payload_bytes
                .saturating_sub(estimate.total_known_payload_bytes);
            if additional_reservation > 0
                && let Some(budget) = options.shared_resource_budget.as_ref()
            {
                let Ok(reservation) = budget.reserve(additional_reservation) else {
                    return false;
                };
                resident_route_reservation = Some(reservation);
            }
            true
        })
    } else {
        false
    };
    let (page_width, page_height) = configured_page_shape(
        width,
        height,
        options
            .watershed_page_shape
            .map(|shape| (shape.width, shape.height)),
    )
    .ok_or(ObjectMarkerOutOfCoreSessionError::InvalidInput)?;
    let mut prepared = Some(prepared);
    let pager_options = PagedWatershedOptions {
        generation_limit: u32::try_from(u64::from(width) * u64::from(height))
            .map_err(|_| ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?,
        maximum_host_payload_bytes: estimate.host_bytes,
        scratch_directory: &options.scratch_directory,
        maximum_scratch_payload_bytes: estimate.scratch_bytes,
        scratch_io_counts: options.scratch_io_counts.clone(),
    };
    let mut pager = match watershed_solver {
        ObjectMarkerOutOfCoreWatershedSolver::Jacobi if use_resident_jacobi => {
            run_resident_jacobi_candidate(
                &mut prepared,
                [width, height],
                [options.page_width, options.page_height],
                backend,
                cancellation,
                progress,
                inject_readback_failure,
                resident_repeat_chunks,
                1,
            )
            .map(|labels| OutOfCoreWatershedPager::ResidentJacobiCandidate {
                width,
                height,
                labels,
            })
        }
        ObjectMarkerOutOfCoreWatershedSolver::Jacobi => {
            ObjectWatershedPagedSession::new_from_initial_pages_with_backend(
                width,
                height,
                pager_options,
                (page_width, page_height),
                backend,
                |origin, extent| initial_labels_page(&mut prepared, origin, extent, cancellation),
            )
            .map(|pager| OutOfCoreWatershedPager::Jacobi(Box::new(pager)))
            .map_err(ObjectMarkerOutOfCoreSessionError::from)
        }
        #[cfg(feature = "internal-candidate-tests")]
        ObjectMarkerOutOfCoreWatershedSolver::LayeredFrontierCandidate => {
            ObjectWatershedFrontierPagedSession::new_from_initial_pages_with_backend(
                width,
                height,
                pager_options,
                (page_width, page_height),
                backend,
                |origin, extent| initial_labels_page(&mut prepared, origin, extent, cancellation),
            )
            .map(|pager| OutOfCoreWatershedPager::LayeredFrontierCandidate(Box::new(pager)))
            .map_err(ObjectMarkerOutOfCoreSessionError::from)
        }
        #[cfg(feature = "internal-candidate-tests")]
        ObjectMarkerOutOfCoreWatershedSolver::ResidentJacobiCandidate {
            chunks_per_submission,
            temporal_steps,
        } => run_resident_jacobi_candidate(
            &mut prepared,
            [width, height],
            [options.page_width, options.page_height],
            backend,
            cancellation,
            progress,
            inject_readback_failure,
            chunks_per_submission,
            temporal_steps,
        )
        .map(|labels| OutOfCoreWatershedPager::ResidentJacobiCandidate {
            width,
            height,
            labels,
        }),
        #[cfg(feature = "internal-candidate-tests")]
        ObjectMarkerOutOfCoreWatershedSolver::FullFrameHybridCandidate
        | ObjectMarkerOutOfCoreWatershedSolver::FullFrameHybridCandidateReadbackFailure => {
            unreachable!()
        }
    }?;
    let _resident_route_reservation = resident_route_reservation;
    #[cfg(feature = "internal-candidate-tests")]
    if test_injections.readback_failure {
        pager.inject_next_page_readback_failure_for_test();
    }
    prepared
        .take()
        .expect("preprocessing state remains owned")
        .try_cleanup()
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    let (_, total_watershed_pages) = pager.page_progress_counts()?;
    progress.transition_to(ObjectMarkerOutOfCorePhase::Watershed, total_watershed_pages);
    loop {
        if cancellation.is_cancelled() {
            return Err(ObjectMarkerOutOfCoreSessionError::Cancelled);
        }
        if pager.poll(cancellation)?.is_some() {
            break;
        }
        if pager.is_converged() {
            break;
        }
        let (completed_pages, total_pages) = pager.page_progress_counts()?;
        progress.set(
            ObjectMarkerOutOfCorePhase::Watershed,
            completed_pages,
            total_pages,
        );
        thread::yield_now();
    }
    if !pager.is_converged() {
        return Err(ObjectMarkerOutOfCoreSessionError::Execution(
            "watershed completed without a convergence state".into(),
        ));
    }
    let (completed_pages, _) = pager.page_progress_counts()?;
    progress.set(
        ObjectMarkerOutOfCorePhase::Watershed,
        completed_pages,
        completed_pages,
    );

    let label_pages = page_count(width, height, options.page_width, options.page_height);
    progress.transition_to(ObjectMarkerOutOfCorePhase::LabelOutput, label_pages);
    let transaction = SinkTransaction::begin(sink, Extent::new_2d(width, height), label_pages)?;
    let contour_enabled = output.config.include_contours;
    let contour_budget = ContourStitchBudget {
        scratch_bytes: options.maximum_contour_scratch_bytes,
        result_bytes: options.maximum_contour_result_bytes,
    };
    let mut stitcher = if contour_enabled {
        Some(
            ContourEdgeStitcher::new(
                width,
                height,
                options.page_width,
                options.page_height,
                contour_budget,
            )
            .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?,
        )
    } else {
        None
    };
    let mut completed = 0_u64;
    for page_index in 0..label_pages {
        if cancellation.is_cancelled() {
            return Err(transaction.abort(ObjectMarkerOutOfCoreSessionError::Cancelled));
        }
        let origin = page_origin(
            page_index,
            width,
            height,
            options.page_width,
            options.page_height,
        );
        let extent = [
            width.saturating_sub(origin[0]).min(options.page_width),
            height.saturating_sub(origin[1]).min(options.page_height),
        ];
        let labels = match pager.read_converged_boundary_page(origin, extent) {
            Ok(labels) => labels,
            Err(error) => return Err(transaction.abort(error.into())),
        };
        if let Some(stitcher) = stitcher.as_mut() {
            let halo = match contour_halo(&mut pager, width, height, origin, extent, &labels) {
                Ok(halo) => halo,
                Err(error) => return Err(transaction.abort(error)),
            };
            let records = match contour_page(
                width,
                height,
                origin,
                extent,
                halo.origin,
                halo.extent,
                &halo.labels,
            ) {
                Ok(records) => records,
                Err(error) => return Err(transaction.abort(error)),
            };
            stitcher
                .push_page(origin, extent, &records)
                .map_err(map_contour_error)?;
        }
        if let Err(source) =
            transaction
                .sink
                .write_label_page(page_index, origin, extent, &labels, cancellation)
        {
            return Err(transaction.abort(map_sink_error(
                ObjectMarkerOutOfCorePhase::LabelOutput,
                source,
                cancellation,
            )));
        }
        completed += 1;
        progress.set(
            ObjectMarkerOutOfCorePhase::LabelOutput,
            completed,
            label_pages,
        );
    }
    if let Err(error) = pager.retire_converged_generations() {
        return Err(transaction.abort(error.into()));
    }
    let ring_count = match stitcher {
        Some(stitcher) => match stitcher.finish_with(|ring| {
            if cancellation.is_cancelled() {
                return Err(ObjectMarkerOutOfCoreSessionError::Cancelled);
            }
            transaction
                .sink
                .write_contour_ring(ring, cancellation)
                .map_err(|source| {
                    map_sink_error(
                        ObjectMarkerOutOfCorePhase::LabelOutput,
                        source,
                        cancellation,
                    )
                })
        }) {
            Ok(count) => count as u64,
            Err(ContourStitchStreamError::Stitch(error)) => {
                return Err(transaction.abort(map_contour_error(error)));
            }
            Err(ContourStitchStreamError::Consumer(error)) => {
                return Err(transaction.abort(error));
            }
        },
        None => 0,
    };
    if cancellation.is_cancelled() {
        return Err(transaction.abort(ObjectMarkerOutOfCoreSessionError::Cancelled));
    }
    transaction.commit()?;
    progress.set(
        ObjectMarkerOutOfCorePhase::LabelOutput,
        label_pages,
        label_pages,
    );
    Ok((label_pages, ring_count))
}

fn map_sink_error(
    phase: ObjectMarkerOutOfCorePhase,
    source: io::Error,
    cancellation: &CancellationToken,
) -> ObjectMarkerOutOfCoreSessionError {
    if cancellation.is_cancelled() && source.kind() == io::ErrorKind::Interrupted {
        ObjectMarkerOutOfCoreSessionError::Cancelled
    } else {
        ObjectMarkerOutOfCoreSessionError::SinkIo { phase, source }
    }
}

fn full_frame_hybrid_host_peak_bytes(
    raw_frame_bytes: u64,
    label_buffer_bytes: u64,
    source_page_bytes: u64,
    profile_workspace_bytes: u64,
    fallback_host_bytes: u64,
) -> Result<u64, ObjectMarkerOutOfCoreSessionError> {
    let materialization_peak = raw_frame_bytes
        .checked_mul(2)
        .and_then(|bytes| bytes.checked_add(source_page_bytes))
        .and_then(|bytes| bytes.checked_add(profile_workspace_bytes))
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    let execution_peak = raw_frame_bytes
        .checked_mul(3)
        .and_then(|bytes| {
            label_buffer_bytes
                .checked_mul(2)
                .and_then(|labels| bytes.checked_add(labels))
        })
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    let output_peak = raw_frame_bytes
        .checked_add(label_buffer_bytes)
        .and_then(|bytes| bytes.checked_add(fallback_host_bytes))
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    Ok(materialization_peak.max(execution_peak).max(output_peak))
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct FullFrameHybridProfile {
    pixel_count: u64,
    foreground_count: u64,
    maximum_horizontal_runs: u32,
    opened_mask: Option<Vec<u8>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FullFrameHybridProfileClass {
    Sparse,
    Checkerboard,
    Dense,
    Fragmented,
    Unknown,
}

fn should_profile_full_frame_hybrid(
    width: u32,
    height: u32,
    format: PixelFormat,
    config: ObjectMarkerConfig,
    options: &ObjectMarkerOutOfCoreOptions,
) -> bool {
    let source_page_shape_supported = match (width, height) {
        (3840, 2160) => matches!(
            (options.page_width, options.page_height),
            (128, 128) | (480, 64)
        ),
        (1920, 1080) => (options.page_width, options.page_height) == (480, 64),
        _ => false,
    };
    let watershed_page_shape_supported = match (width, height) {
        (3840, 2160) => Some(ObjectMarkerWatershedPageShape::new(2048, 2048)),
        (1920, 1080) => Some(ObjectMarkerWatershedPageShape::new(1920, 1080)),
        _ => None,
    };
    source_page_shape_supported
        && format == PixelFormat::Rgba8
        && config == ObjectMarkerConfig::default()
        && options.page_order == ObjectMarkerOutOfCorePageOrder::RowMajor
        && options.watershed_page_shape == watershed_page_shape_supported
}

#[cfg(all(test, feature = "internal-candidate-tests"))]
fn full_frame_hybrid_profile(
    rgba: &[u8],
    width: u32,
    height: u32,
) -> Result<FullFrameHybridProfile, ObjectMarkerOutOfCoreSessionError> {
    full_frame_hybrid_profile_with_cancellation(rgba, width, height, || false)
}

fn full_frame_hybrid_profile_with_cancellation<C>(
    rgba: &[u8],
    width: u32,
    height: u32,
    mut is_cancelled: C,
) -> Result<FullFrameHybridProfile, ObjectMarkerOutOfCoreSessionError>
where
    C: FnMut() -> bool,
{
    if width == 0 || height == 0 {
        return Err(ObjectMarkerOutOfCoreSessionError::InvalidInput);
    }
    let pixel_count = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    let expected_bytes = usize::try_from(
        pixel_count
            .checked_mul(4)
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?,
    )
    .map_err(|_| ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    if rgba.len() != expected_bytes {
        return Err(ObjectMarkerOutOfCoreSessionError::InvalidInput);
    }
    let width_usize = usize::try_from(width)
        .map_err(|_| ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    let height_usize = usize::try_from(height)
        .map_err(|_| ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    let words_per_row = width_usize
        .checked_add(63)
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?
        / 64;
    let word_count = words_per_row
        .checked_mul(height_usize)
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    let mut threshold = zeroed_u64_vec(word_count)?;
    let (pixels, remainder) = rgba.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(ObjectMarkerOutOfCoreSessionError::InvalidInput);
    }
    let mut raw_foreground_count = 0_u128;
    for (index, pixel) in pixels.iter().enumerate() {
        if index.is_multiple_of(width_usize) && is_cancelled() {
            return Err(ObjectMarkerOutOfCoreSessionError::Cancelled);
        }
        let weighted =
            f32::from(pixel[0]) * 54.0 + f32::from(pixel[1]) * 183.0 + f32::from(pixel[2]) * 19.0;
        if (weighted / 256.0 + 0.5).floor() >= 128.0 {
            let y = index / width_usize;
            let x = index % width_usize;
            threshold[y * words_per_row + x / 64] |= 1_u64 << (x % 64);
            raw_foreground_count += 1;
        }
    }
    let pixel_count = u128::from(pixel_count);
    let raw_density_supported = (raw_foreground_count * 100 >= pixel_count
        && raw_foreground_count * 100 <= pixel_count * 20)
        || (raw_foreground_count * 100 >= pixel_count * 40
            && raw_foreground_count * 100 <= pixel_count * 60)
        || (raw_foreground_count * 100 >= pixel_count * 60
            && raw_foreground_count * 100 <= pixel_count * 75)
        || (raw_foreground_count * 100 >= pixel_count * 80
            && raw_foreground_count * 100 <= pixel_count * 99);
    if !raw_density_supported {
        let opened_mask =
            profile_opened_mask(threshold, width_usize, height_usize, &mut is_cancelled)?;
        return Ok(FullFrameHybridProfile {
            pixel_count: pixel_count as u64,
            foreground_count: 0,
            maximum_horizontal_runs: 0,
            opened_mask: Some(opened_mask),
        });
    }
    let mut eroded = zeroed_u64_vec(word_count)?;
    for y in 0..height_usize {
        if is_cancelled() {
            return Err(ObjectMarkerOutOfCoreSessionError::Cancelled);
        }
        let row_start = y * words_per_row;
        let above_start = y.saturating_sub(1) * words_per_row;
        let below_start = (y + 1).min(height_usize - 1) * words_per_row;
        let row = &threshold[row_start..row_start + words_per_row];
        for word_index in 0..words_per_row {
            let center = row[word_index];
            eroded[row_start + word_index] = center
                & profile_left_neighbor_word(row, word_index)
                & profile_right_neighbor_word(row, word_index, width_usize)
                & threshold[above_start + word_index]
                & threshold[below_start + word_index];
        }
    }
    let mut foreground_count = 0_u64;
    let mut maximum_horizontal_runs = 0_u32;
    for y in 0..height_usize {
        if is_cancelled() {
            return Err(ObjectMarkerOutOfCoreSessionError::Cancelled);
        }
        let row_start = y * words_per_row;
        let above_start = y.saturating_sub(1) * words_per_row;
        let below_start = (y + 1).min(height_usize - 1) * words_per_row;
        let row = &eroded[row_start..row_start + words_per_row];
        let mut runs = 0_u64;
        let mut previous_word_high_bit = 0_u64;
        for word_index in 0..words_per_row {
            let center = row[word_index];
            let mut opened = center
                | profile_left_neighbor_word(row, word_index)
                | profile_right_neighbor_word(row, word_index, width_usize)
                | eroded[above_start + word_index]
                | eroded[below_start + word_index];
            if word_index + 1 == words_per_row {
                opened &= profile_last_word_mask(width_usize);
            }
            foreground_count = foreground_count
                .checked_add(u64::from(opened.count_ones()))
                .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
            let left_neighbor = (opened << 1) | previous_word_high_bit;
            runs += u64::from((opened & !left_neighbor).count_ones());
            previous_word_high_bit = opened >> 63;
        }
        maximum_horizontal_runs = maximum_horizontal_runs.max(
            u32::try_from(runs)
                .map_err(|_| ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?,
        );
    }
    Ok(FullFrameHybridProfile {
        pixel_count: u64::try_from(pixel_count)
            .map_err(|_| ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?,
        foreground_count,
        maximum_horizontal_runs,
        opened_mask: None,
    })
}

fn profile_opened_mask(
    threshold: Vec<u64>,
    width: usize,
    height: usize,
    is_cancelled: &mut impl FnMut() -> bool,
) -> Result<Vec<u8>, ObjectMarkerOutOfCoreSessionError> {
    let words_per_row = width
        .checked_add(63)
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?
        / 64;
    let word_count = words_per_row
        .checked_mul(height)
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    if threshold.len() != word_count {
        return Err(ObjectMarkerOutOfCoreSessionError::InvalidInput);
    }
    let mut eroded = zeroed_u64_vec(word_count)?;
    for y in 0..height {
        if is_cancelled() {
            return Err(ObjectMarkerOutOfCoreSessionError::Cancelled);
        }
        let row_start = y * words_per_row;
        let above_start = y.saturating_sub(1) * words_per_row;
        let below_start = (y + 1).min(height - 1) * words_per_row;
        let row = &threshold[row_start..row_start + words_per_row];
        for word_index in 0..words_per_row {
            eroded[row_start + word_index] = row[word_index]
                & profile_left_neighbor_word(row, word_index)
                & profile_right_neighbor_word(row, word_index, width)
                & threshold[above_start + word_index]
                & threshold[below_start + word_index];
        }
    }
    drop(threshold);
    let pixel_count = width
        .checked_mul(height)
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    let mut opened = Vec::new();
    opened.try_reserve_exact(pixel_count).map_err(|_| {
        ObjectMarkerOutOfCoreSessionError::AllocationFailure {
            requested_bytes: u64::try_from(pixel_count).unwrap_or(u64::MAX),
        }
    })?;
    opened.resize(pixel_count, 0);
    for y in 0..height {
        if is_cancelled() {
            return Err(ObjectMarkerOutOfCoreSessionError::Cancelled);
        }
        let row_start = y * words_per_row;
        let above_start = y.saturating_sub(1) * words_per_row;
        let below_start = (y + 1).min(height - 1) * words_per_row;
        let row = &eroded[row_start..row_start + words_per_row];
        for word_index in 0..words_per_row {
            let mut word = row[word_index]
                | profile_left_neighbor_word(row, word_index)
                | profile_right_neighbor_word(row, word_index, width)
                | eroded[above_start + word_index]
                | eroded[below_start + word_index];
            if word_index + 1 == words_per_row {
                word &= profile_last_word_mask(width);
            }
            let first_x = word_index * 64;
            let valid_bits = (width - first_x).min(64);
            for bit in 0..valid_bits {
                opened[y * width + first_x + bit] = ((word >> bit) & 1) as u8;
            }
        }
    }
    Ok(opened)
}

fn profile_left_neighbor_word(row: &[u64], word_index: usize) -> u64 {
    if word_index == 0 {
        (row[word_index] << 1) | (row[word_index] & 1)
    } else {
        (row[word_index] << 1) | (row[word_index - 1] >> 63)
    }
}

fn profile_right_neighbor_word(row: &[u64], word_index: usize, width: usize) -> u64 {
    if word_index + 1 < row.len() {
        (row[word_index] >> 1) | (row[word_index + 1] << 63)
    } else {
        let last_bit = (width - 1) % 64;
        let border_bit = if row[word_index] & (1_u64 << last_bit) != 0 {
            1_u64 << last_bit
        } else {
            0
        };
        (row[word_index] >> 1) | border_bit
    }
}

fn profile_last_word_mask(width: usize) -> u64 {
    match width % 64 {
        0 => u64::MAX,
        remainder => (1_u64 << remainder) - 1,
    }
}

fn full_frame_hybrid_profile_workspace_bytes(
    width: u32,
    height: u32,
) -> Result<u64, ObjectMarkerOutOfCoreSessionError> {
    let packed = u64::from(width)
        .checked_add(63)
        .map(|width_words| width_words / 64)
        .and_then(|words_per_row| words_per_row.checked_mul(u64::from(height)))
        .and_then(|words| words.checked_mul(8))
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    let erosion_peak = packed
        .checked_mul(2)
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    let materialize_peak = packed
        .checked_add(pixels)
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    Ok(erosion_peak.max(materialize_peak))
}

#[cfg(all(test, feature = "internal-candidate-tests"))]
fn classify_full_frame_hybrid_profile(
    profile: FullFrameHybridProfile,
) -> FullFrameHybridProfileClass {
    classify_full_frame_hybrid_profile_ref(&profile)
}

fn classify_full_frame_hybrid_profile_ref(
    profile: &FullFrameHybridProfile,
) -> FullFrameHybridProfileClass {
    let pixels = u128::from(profile.pixel_count);
    let foreground = u128::from(profile.foreground_count);
    if pixels == 0 || foreground > pixels {
        return FullFrameHybridProfileClass::Unknown;
    }
    let sparse_density = foreground * 100 >= pixels && foreground * 100 <= pixels * 20;
    if sparse_density && profile.maximum_horizontal_runs <= 2 {
        return FullFrameHybridProfileClass::Sparse;
    }
    let checkerboard_density = foreground * 100 >= pixels * 40 && foreground * 100 <= pixels * 60;
    if checkerboard_density && profile.maximum_horizontal_runs >= 3 {
        return FullFrameHybridProfileClass::Checkerboard;
    }
    let fragmented_density = foreground * 100 >= pixels * 60 && foreground * 100 <= pixels * 75;
    if fragmented_density && (3..=8).contains(&profile.maximum_horizontal_runs) {
        return FullFrameHybridProfileClass::Fragmented;
    }
    let dense_density = foreground * 100 >= pixels * 80 && foreground * 100 <= pixels * 99;
    if dense_density && profile.maximum_horizontal_runs <= 2 {
        return FullFrameHybridProfileClass::Dense;
    }
    FullFrameHybridProfileClass::Unknown
}

fn should_route_full_frame_hybrid_profile(
    profile_class: FullFrameHybridProfileClass,
    options: &ObjectMarkerOutOfCoreOptions,
) -> bool {
    match profile_class {
        FullFrameHybridProfileClass::Sparse | FullFrameHybridProfileClass::Checkerboard => true,
        FullFrameHybridProfileClass::Dense | FullFrameHybridProfileClass::Fragmented => {
            options.page_width == 480 && options.page_height == 64
        }
        FullFrameHybridProfileClass::Unknown => false,
    }
}

fn full_frame_hybrid_gpu_peak_bytes(
    plan: &fluxen_gpu::RenderPlan,
) -> Result<u64, ObjectMarkerOutOfCoreSessionError> {
    plan.known_execution_payload_estimate(&[])
        .map(|estimate| estimate.total_bytes)
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))
}

fn full_frame_candidate_plan(
    descriptor: FrameDesc,
    config: ObjectMarkerConfig,
) -> Result<
    (
        fluxen_gpu::TextureId,
        fluxen_gpu::BufferId,
        fluxen_gpu::RenderPlan,
    ),
    ObjectMarkerOutOfCoreSessionError,
> {
    let (graph, input, labels) = full_frame_candidate_graph(descriptor, config)?;
    let plan = graph
        .finish()
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    Ok((input, labels, plan))
}

fn full_frame_candidate_graph(
    descriptor: FrameDesc,
    config: ObjectMarkerConfig,
) -> Result<
    (RenderGraph, fluxen_gpu::TextureId, fluxen_gpu::BufferId),
    ObjectMarkerOutOfCoreSessionError,
> {
    let mut graph = RenderGraph::new();
    let mut image = descriptor.image;
    image.usage |= TextureUsage::SAMPLED | TextureUsage::COPY_DST;
    let input = graph
        .import_texture(image)
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    let upload_bytes = usize::try_from(
        u64::from(descriptor.image.extent.width)
            .checked_mul(u64::from(descriptor.image.extent.height))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?,
    )
    .map_err(|_| ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    graph
        .add_upload(input, zeroed_vec(upload_bytes)?)
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    let mut config = config;
    config.include_contours = false;
    let output = ObjectMarkerNode::with_config(input, config)
        .attach(&mut graph)
        .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?;
    let labels = output.labels_and_status;
    Ok((graph, input, labels))
}

fn materialize_full_frame_source<S: ObjectMarkerOutOfCorePageSource>(
    source: &mut S,
    width: u32,
    height: u32,
    format: PixelFormat,
    page_shape: [u32; 2],
    page_order: ObjectMarkerOutOfCorePageOrder,
    cancellation: &CancellationToken,
) -> Result<Vec<u8>, ObjectMarkerOutOfCoreSessionError> {
    if format != PixelFormat::Rgba8 || page_shape.contains(&0) {
        return Err(ObjectMarkerOutOfCoreSessionError::InvalidInput);
    }
    let page_total = page_count(width, height, page_shape[0], page_shape[1]);
    let frame_size = usize::try_from(
        u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?,
    )
    .map_err(|_| ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    let mut frame = zeroed_vec(frame_size)?;
    for request_index in 0..page_total {
        if cancellation.is_cancelled() {
            return Err(ObjectMarkerOutOfCoreSessionError::Cancelled);
        }
        let page_index = match page_order {
            ObjectMarkerOutOfCorePageOrder::RowMajor => request_index,
            ObjectMarkerOutOfCorePageOrder::Reverse => page_total - 1 - request_index,
        };
        let origin = page_origin(page_index, width, height, page_shape[0], page_shape[1]);
        let extent = [
            width.saturating_sub(origin[0]).min(page_shape[0]),
            height.saturating_sub(origin[1]).min(page_shape[1]),
        ];
        let page_size = usize::try_from(u64::from(extent[0]) * u64::from(extent[1]) * 4)
            .map_err(|_| ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
        let mut page = zeroed_vec(page_size)?;
        let actual = source
            .read_page(page_index, origin, extent, &mut page, cancellation)
            .map_err(|source| ObjectMarkerOutOfCoreSessionError::SourceIo { page_index, source })?;
        if actual != page_size {
            return Err(ObjectMarkerOutOfCoreSessionError::IncompleteSourcePage {
                page_index,
                expected_bytes: page_size,
                actual_bytes: actual,
            });
        }
        for row in 0..extent[1] as usize {
            let source_start = row * extent[0] as usize * 4;
            let destination_start =
                ((origin[1] as usize + row) * width as usize + origin[0] as usize) * 4;
            let row_bytes = extent[0] as usize * 4;
            frame[destination_start..destination_start + row_bytes]
                .copy_from_slice(&page[source_start..source_start + row_bytes]);
        }
    }
    Ok(frame)
}

fn zeroed_vec(length: usize) -> Result<Vec<u8>, ObjectMarkerOutOfCoreSessionError> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(length).map_err(|_| {
        ObjectMarkerOutOfCoreSessionError::AllocationFailure {
            requested_bytes: length as u64,
        }
    })?;
    bytes.resize(length, 0);
    Ok(bytes)
}

fn zeroed_u64_vec(length: usize) -> Result<Vec<u64>, ObjectMarkerOutOfCoreSessionError> {
    let mut words = Vec::new();
    words.try_reserve_exact(length).map_err(|_| {
        ObjectMarkerOutOfCoreSessionError::AllocationFailure {
            requested_bytes: u64::try_from(length)
                .ok()
                .and_then(|count| count.checked_mul(8))
                .unwrap_or(u64::MAX),
        }
    })?;
    words.resize(length, 0);
    Ok(words)
}

struct ReplayFrameSource {
    bytes: Vec<u8>,
    width: u32,
    page_width: u32,
    page_height: u32,
}

impl ObjectMarkerOutOfCorePageSource for ReplayFrameSource {
    fn read_page(
        &mut self,
        _page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        destination: &mut [u8],
        cancellation: &CancellationToken,
    ) -> io::Result<usize> {
        if cancellation.is_cancelled() {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "cancelled"));
        }
        let expected = extent[0] as usize * extent[1] as usize * 4;
        if destination.len() != expected || self.page_width == 0 || self.page_height == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid replay page",
            ));
        }
        for row in 0..extent[1] as usize {
            let source_start =
                ((origin[1] as usize + row) * self.width as usize + origin[0] as usize) * 4;
            let destination_start = row * extent[0] as usize * 4;
            let row_bytes = extent[0] as usize * 4;
            destination[destination_start..destination_start + row_bytes]
                .copy_from_slice(&self.bytes[source_start..source_start + row_bytes]);
        }
        Ok(expected)
    }
}

enum FullFrameHybridFailure {
    Fatal(ObjectMarkerOutOfCoreSessionError),
    Recoverable(String),
}

struct FullFrameHybridExecution {
    descriptor: FrameDesc,
    session: GraphSession,
    inject_readback_failure: bool,
    range: BufferRange,
}

fn run_full_frame_candidate(
    execution: FullFrameHybridExecution,
    frame: Vec<u8>,
    cancellation: &CancellationToken,
    progress: &WorkerProgress,
) -> Result<Vec<u32>, FullFrameHybridFailure> {
    let FullFrameHybridExecution {
        descriptor,
        mut session,
        inject_readback_failure,
        range,
    } = execution;
    session
        .submit_buffer(descriptor, frame)
        .map_err(|error| FullFrameHybridFailure::Recoverable(format!("submission: {error}")))?;
    progress.transition_to(ObjectMarkerOutOfCorePhase::Watershed, 1);
    #[cfg(feature = "internal-candidate-tests")]
    if inject_readback_failure {
        session.inject_next_output_readback_failure_for_test();
    }
    #[cfg(not(feature = "internal-candidate-tests"))]
    let _ = inject_readback_failure;
    loop {
        if cancellation.is_cancelled() {
            return Err(FullFrameHybridFailure::Fatal(
                ObjectMarkerOutOfCoreSessionError::Cancelled,
            ));
        }
        match session
            .poll_buffer_page()
            .map_err(|error| FullFrameHybridFailure::Recoverable(format!("readback: {error}")))?
        {
            Some(crate::BufferOutputStreamEvent::Page(page)) => {
                if page.range != range || page.bytes.len() as u64 != range.size {
                    return Err(FullFrameHybridFailure::Fatal(
                        ObjectMarkerOutOfCoreSessionError::Execution(
                            "full-frame Object Marker returned an incomplete label buffer".into(),
                        ),
                    ));
                }
                let (words, remainder) = page.bytes.as_chunks::<4>();
                if !remainder.is_empty() || words.is_empty() {
                    return Err(FullFrameHybridFailure::Fatal(
                        ObjectMarkerOutOfCoreSessionError::Execution(
                            "full-frame Object Marker returned misaligned labels".into(),
                        ),
                    ));
                }
                let pixel_count = usize::try_from(
                    u64::from(descriptor.image.extent.width)
                        * u64::from(descriptor.image.extent.height),
                )
                .map_err(|_| {
                    FullFrameHybridFailure::Fatal(
                        ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow,
                    )
                })?;
                if words.len() != pixel_count + 1 {
                    return Err(FullFrameHybridFailure::Fatal(
                        ObjectMarkerOutOfCoreSessionError::Execution(
                            "full-frame Object Marker returned an invalid label/status word count"
                                .into(),
                        ),
                    ));
                }
                let status = u32::from_ne_bytes(*words.last().expect("validated status word"));
                if status != 0 {
                    return Err(FullFrameHybridFailure::Fatal(
                        ObjectMarkerOutOfCoreSessionError::Execution(format!(
                            "full-frame Object Marker status word reported failure ({status})"
                        )),
                    ));
                }
                let mut labels = Vec::new();
                labels.try_reserve_exact(pixel_count).map_err(|_| {
                    FullFrameHybridFailure::Fatal(
                        ObjectMarkerOutOfCoreSessionError::AllocationFailure {
                            requested_bytes: (pixel_count * 4) as u64,
                        },
                    )
                })?;
                labels.extend(
                    words[..pixel_count]
                        .iter()
                        .map(|word| u32::from_ne_bytes(*word)),
                );
                progress.set(ObjectMarkerOutOfCorePhase::Watershed, 1, 1);
                return Ok(labels);
            }
            Some(crate::BufferOutputStreamEvent::Complete { .. }) => {
                return Err(FullFrameHybridFailure::Fatal(
                    ObjectMarkerOutOfCoreSessionError::Execution(
                        "full-frame Object Marker completed without a label page".into(),
                    ),
                ));
            }
            Some(crate::BufferOutputStreamEvent::Cancelled { .. }) => {
                return Err(FullFrameHybridFailure::Fatal(
                    ObjectMarkerOutOfCoreSessionError::Cancelled,
                ));
            }
            None => thread::yield_now(),
        }
    }
}

struct FullFrameHybridOutputContext<'a> {
    width: u32,
    height: u32,
    output: ObjectMarkerOutput,
    options: ObjectMarkerOutOfCoreOptions,
    cancellation: &'a CancellationToken,
    progress: &'a WorkerProgress,
}

fn finish_candidate_output<K: ObjectMarkerOutOfCoreResultSink>(
    mut pager: OutOfCoreWatershedPager,
    sink: &mut K,
    context: FullFrameHybridOutputContext<'_>,
) -> Result<(u64, u64), ObjectMarkerOutOfCoreSessionError> {
    let FullFrameHybridOutputContext {
        width,
        height,
        output,
        options,
        cancellation,
        progress,
    } = context;
    let total = page_count(width, height, options.page_width, options.page_height);
    progress.transition_to(ObjectMarkerOutOfCorePhase::LabelOutput, total);
    let transaction = SinkTransaction::begin(sink, Extent::new_2d(width, height), total)?;
    let mut stitcher = if output.config.include_contours {
        Some(
            ContourEdgeStitcher::new(
                width,
                height,
                options.page_width,
                options.page_height,
                ContourStitchBudget {
                    scratch_bytes: options.maximum_contour_scratch_bytes,
                    result_bytes: options.maximum_contour_result_bytes,
                },
            )
            .map_err(|error| ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()))?,
        )
    } else {
        None
    };
    for page_index in 0..total {
        if cancellation.is_cancelled() {
            return Err(transaction.abort(ObjectMarkerOutOfCoreSessionError::Cancelled));
        }
        let origin = page_origin(
            page_index,
            width,
            height,
            options.page_width,
            options.page_height,
        );
        let extent = [
            width.saturating_sub(origin[0]).min(options.page_width),
            height.saturating_sub(origin[1]).min(options.page_height),
        ];
        let labels = match pager.read_converged_boundary_page(origin, extent) {
            Ok(labels) => labels,
            Err(error) => return Err(transaction.abort(error.into())),
        };
        if let Some(stitcher) = stitcher.as_mut() {
            let halo = match contour_halo(&mut pager, width, height, origin, extent, &labels) {
                Ok(halo) => halo,
                Err(error) => return Err(transaction.abort(error)),
            };
            let records = match contour_page(
                width,
                height,
                origin,
                extent,
                halo.origin,
                halo.extent,
                &halo.labels,
            ) {
                Ok(records) => records,
                Err(error) => return Err(transaction.abort(error)),
            };
            if let Err(error) = stitcher.push_page(origin, extent, &records) {
                return Err(transaction.abort(map_contour_error(error)));
            }
        }
        if let Err(source) =
            transaction
                .sink
                .write_label_page(page_index, origin, extent, &labels, cancellation)
        {
            return Err(transaction.abort(map_sink_error(
                ObjectMarkerOutOfCorePhase::LabelOutput,
                source,
                cancellation,
            )));
        }
        progress.set(
            ObjectMarkerOutOfCorePhase::LabelOutput,
            page_index + 1,
            total,
        );
    }
    let rings = match stitcher {
        Some(stitcher) => match stitcher.finish_with(|ring| {
            transaction
                .sink
                .write_contour_ring(ring, cancellation)
                .map_err(|source| {
                    map_sink_error(
                        ObjectMarkerOutOfCorePhase::LabelOutput,
                        source,
                        cancellation,
                    )
                })
        }) {
            Ok(count) => count as u64,
            Err(ContourStitchStreamError::Stitch(error)) => {
                return Err(transaction.abort(map_contour_error(error)));
            }
            Err(ContourStitchStreamError::Consumer(error)) => {
                return Err(transaction.abort(error));
            }
        },
        None => 0,
    };
    transaction.commit()?;
    progress.set(ObjectMarkerOutOfCorePhase::LabelOutput, total, total);
    Ok((total, rings))
}

fn contour_page(
    width: u32,
    height: u32,
    origin: [u32; 2],
    extent: [u32; 2],
    halo_origin: [u32; 2],
    halo_extent: [u32; 2],
    labels: &[u32],
) -> Result<Vec<ContourEdgeRecord>, ObjectMarkerOutOfCoreSessionError> {
    let expected = usize::try_from(u64::from(halo_extent[0]) * u64::from(halo_extent[1]))
        .map_err(|_| ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    if labels.len() != expected {
        return Err(ObjectMarkerOutOfCoreSessionError::InvalidInput);
    }
    let mut records = Vec::new();
    let reserve = usize::try_from(u64::from(extent[0]) * u64::from(extent[1]) * 4)
        .map_err(|_| ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    records
        .try_reserve_exact(reserve)
        .map_err(|_| ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    for y in 0..extent[1] {
        for x in 0..extent[0] {
            let gx = origin[0] + x;
            let gy = origin[1] + y;
            let center =
                labels[((gy - halo_origin[1]) * halo_extent[0] + gx - halo_origin[0]) as usize];
            if center <= 1 || center == u32::MAX {
                continue;
            }
            for (direction, (dx, dy)) in [
                (0_i32, (0_i32, -1_i32)),
                (1, (1, 0)),
                (2, (0, 1)),
                (3, (-1, 0)),
            ] {
                let nx = gx as i64 + i64::from(dx);
                let ny = gy as i64 + i64::from(dy);
                let neighbor =
                    if nx < 0 || ny < 0 || nx >= i64::from(width) || ny >= i64::from(height) {
                        1
                    } else {
                        let local_x = nx as u32 - halo_origin[0];
                        let local_y = ny as u32 - halo_origin[1];
                        labels[(local_y * halo_extent[0] + local_x) as usize]
                    };
                if neighbor != center {
                    records.push(ContourEdgeRecord {
                        edge: ContourEdgeIdentity {
                            x: gx,
                            y: gy,
                            direction: direction as u8,
                        },
                        label: Some(center),
                    });
                }
            }
        }
    }
    Ok(records)
}

struct ContourHalo {
    origin: [u32; 2],
    extent: [u32; 2],
    labels: Vec<u32>,
}

fn contour_halo(
    pager: &mut OutOfCoreWatershedPager,
    width: u32,
    height: u32,
    origin: [u32; 2],
    extent: [u32; 2],
    core: &[u32],
) -> Result<ContourHalo, ObjectMarkerOutOfCoreSessionError> {
    let left = u32::from(origin[0] > 0);
    let top = u32::from(origin[1] > 0);
    let right = u32::from(origin[0].saturating_add(extent[0]) < width);
    let bottom = u32::from(origin[1].saturating_add(extent[1]) < height);
    let halo_origin = [origin[0] - left, origin[1] - top];
    let halo_extent = [extent[0] + left + right, extent[1] + top + bottom];
    let halo_len = usize::try_from(u64::from(halo_extent[0]) * u64::from(halo_extent[1]))
        .map_err(|_| ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    let core_len = usize::try_from(u64::from(extent[0]) * u64::from(extent[1]))
        .map_err(|_| ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    if core.len() != core_len {
        return Err(ObjectMarkerOutOfCoreSessionError::InvalidInput);
    }
    let mut halo = Vec::new();
    halo.try_reserve_exact(halo_len)
        .map_err(|_| ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    halo.resize(halo_len, 1);
    for row in 0..extent[1] as usize {
        let source = row * extent[0] as usize;
        let destination = (row + top as usize) * halo_extent[0] as usize + left as usize;
        halo[destination..destination + extent[0] as usize]
            .copy_from_slice(&core[source..source + extent[0] as usize]);
    }
    if top != 0 {
        let page =
            pager.read_converged_boundary_page([origin[0], origin[1] - 1], [extent[0], 1])?;
        let start = left as usize;
        halo[start..start + extent[0] as usize].copy_from_slice(&page);
    }
    if bottom != 0 {
        let page = pager
            .read_converged_boundary_page([origin[0], origin[1] + extent[1]], [extent[0], 1])?;
        let start = (top as usize + extent[1] as usize) * halo_extent[0] as usize + left as usize;
        halo[start..start + extent[0] as usize].copy_from_slice(&page);
    }
    if left != 0 {
        let page =
            pager.read_converged_boundary_page([origin[0] - 1, origin[1]], [1, extent[1]])?;
        for row in 0..extent[1] as usize {
            halo[(row + top as usize) * halo_extent[0] as usize] = page[row];
        }
    }
    if right != 0 {
        let page = pager
            .read_converged_boundary_page([origin[0] + extent[0], origin[1]], [1, extent[1]])?;
        for row in 0..extent[1] as usize {
            halo[(row + top as usize) * halo_extent[0] as usize
                + left as usize
                + extent[0] as usize] = page[row];
        }
    }
    Ok(ContourHalo {
        origin: halo_origin,
        extent: halo_extent,
        labels: halo,
    })
}

fn map_contour_error(error: ContourStitchError) -> ObjectMarkerOutOfCoreSessionError {
    ObjectMarkerOutOfCoreSessionError::Execution(error.to_string())
}

fn map_prepared_error(error: PreparedMarkerError) -> ObjectMarkerOutOfCoreSessionError {
    match error {
        PreparedMarkerError::Mask(
            fluxen_algorithms::ObjectMarkerOutOfCoreMaskError::Cancelled { .. },
        ) => ObjectMarkerOutOfCoreSessionError::Cancelled,
        PreparedMarkerError::Mask(
            fluxen_algorithms::ObjectMarkerOutOfCoreMaskError::SourceIo { page_index, source },
        ) => ObjectMarkerOutOfCoreSessionError::SourceIo { page_index, source },
        PreparedMarkerError::Mask(
            fluxen_algorithms::ObjectMarkerOutOfCoreMaskError::IncompletePage {
                page_index,
                expected_bytes,
                actual_bytes,
            },
        ) => ObjectMarkerOutOfCoreSessionError::IncompleteSourcePage {
            page_index,
            expected_bytes,
            actual_bytes,
        },
        error => ObjectMarkerOutOfCoreSessionError::Execution(error.to_string()),
    }
}

fn page_count(width: u32, height: u32, page_width: u32, page_height: u32) -> u64 {
    u64::from(width.div_ceil(page_width)) * u64::from(height.div_ceil(page_height))
}

fn page_origin(
    page_index: u64,
    width: u32,
    _height: u32,
    page_width: u32,
    page_height: u32,
) -> [u32; 2] {
    let columns = u64::from(width.div_ceil(page_width));
    [
        ((page_index % columns) * u64::from(page_width)) as u32,
        ((page_index / columns) * u64::from(page_height)) as u32,
    ]
}

fn contour_output_memory_bounds(
    maximum_edges: u64,
    ring_header_bytes: u64,
    point_bytes: u64,
) -> Result<(u64, u64), ObjectMarkerOutOfCoreSessionError> {
    let result_bytes = maximum_edges
        .checked_mul(
            ring_header_bytes
                .checked_add(point_bytes)
                .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?,
        )
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    let largest_ring_points_capacity = maximum_edges
        .checked_mul(2)
        .and_then(|capacity| capacity.checked_mul(point_bytes))
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    let largest_ring_bytes = ring_header_bytes
        .checked_add(largest_ring_points_capacity)
        .ok_or(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)?;
    Ok((largest_ring_bytes, result_bytes))
}

#[cfg(test)]
mod progress_tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn worker_retirement_reports_disconnect_once() {
        let (sender, receiver) = sync_channel(1);
        let mut worker = ObjectMarkerOutOfCoreWorker {
            cancellation: CancellationToken::new(),
            progress: Arc::new(WorkerProgress {
                snapshot: Mutex::new(ObjectMarkerOutOfCoreEvent::Progress {
                    phase: ObjectMarkerOutOfCorePhase::ThresholdAndOpening,
                    completed_pages: 0,
                    total_pages: 1,
                }),
            }),
            result_receiver: Some(receiver),
            worker: None,
        };
        drop(sender);
        assert!(matches!(
            worker.poll(),
            Err(ObjectMarkerOutOfCoreSessionError::WorkerDisconnected)
        ));
        let repeated = [worker.poll(), worker.poll()];
        assert!(
            repeated.iter().all(|result| matches!(result, Ok(None))),
            "disconnection must be delivered once: {repeated:?}"
        );
    }

    #[test]
    fn resident_solver_selector_covers_measured_large_workload_families() {
        assert!(should_use_resident_jacobi(57_600, 51_840, 1));
        assert!(should_use_resident_jacobi(57_600, 57_600, 1));
        assert!(should_use_resident_jacobi(57_600, 40_000, 1));
        assert!(should_use_resident_jacobi(2_073_600, 50_000, 2));
        assert!(should_use_resident_jacobi(8_294_400, 165_888, 2));
        assert!(should_use_resident_jacobi(8_294_400, 6_635_520, 1));
        assert!(!should_use_resident_jacobi(57_600, 11_519, 1));
        assert!(!should_use_resident_jacobi(57_600, 40_000, 2));
        assert!(should_use_resident_jacobi(8_294_400, 2_800_000, 1));
        assert!(should_use_resident_jacobi(8_294_400, 7_500_000, 1));
        assert!(!should_use_resident_jacobi(33_177_600, 3_000_000, 2));
        assert!(!should_use_resident_jacobi(8_294_401, 6_635_521, 1));
        assert!(!should_use_resident_jacobi(2_073_600, 1_000, 1));
        assert!(!should_use_resident_jacobi(2_073_600, 50_000, 3));
        assert!(!should_use_resident_jacobi(2_073_600, 1_000_000, 16_200));
        assert!(!should_use_resident_jacobi(8_192, 8_192, 1));
        assert!(!should_use_resident_jacobi(0, 0, 0));
    }

    #[test]
    fn resident_repeat_group_uses_group_one_only_for_measured_large_sparse_masks() {
        assert_eq!(resident_repeat_group_chunks(2_073_600, 100_000, 2), 1);
        assert_eq!(resident_repeat_group_chunks(8_294_400, 165_888, 2), 4);
        assert_eq!(resident_repeat_group_chunks(8_294_400, 2_800_000, 1), 4);
        assert_eq!(resident_repeat_group_chunks(8_294_400, 6_635_520, 1), 4);
        assert_eq!(resident_repeat_group_chunks(2_073_600, 10_000, 1), 4);
        assert_eq!(resident_repeat_group_chunks(2_073_600, 100_000, 3), 4);
        assert_eq!(resident_repeat_group_chunks(33_177_600, 500_000, 2), 4);
    }

    #[test]
    fn out_of_core_preflight_accounts_for_the_selected_watershed_page_shape() {
        let directory = std::env::temp_dir().join(format!(
            "motionforge-ooc-watershed-page-shape-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let options = ObjectMarkerOutOfCoreOptions {
            page_width: 64,
            page_height: 32,
            page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
            watershed_page_shape: Some(ObjectMarkerWatershedPageShape::new(64, 32)),
            scratch_directory: directory.clone(),
            maximum_scratch_payload_bytes: u64::MAX,
            maximum_host_payload_bytes: u64::MAX,
            maximum_gpu_payload_bytes: u64::MAX,
            maximum_transfer_staging_bytes: u64::MAX,
            maximum_contour_scratch_bytes: u64::MAX,
            maximum_contour_result_bytes: u64::MAX,
            maximum_total_known_payload_bytes: u64::MAX,
            shared_resource_budget: None,
            scratch_io_counts: None,
        };
        let estimate = ObjectMarkerOutOfCoreWorker::estimate(
            640,
            360,
            PixelFormat::Rgba8,
            ObjectMarkerConfig::default(),
            false,
            &options,
        )
        .unwrap();
        assert_eq!(
            estimate.gpu_bytes,
            crate::watershed_page_session::known_page_gpu_payload_bytes(64, 32).unwrap()
        );
        assert_ne!(
            estimate.gpu_bytes,
            crate::watershed_page_session::known_page_gpu_payload_bytes(640, 360).unwrap()
        );
        let invalid_options = ObjectMarkerOutOfCoreOptions {
            watershed_page_shape: Some(ObjectMarkerWatershedPageShape::new(8, 32)),
            ..options.clone()
        };
        assert!(matches!(
            ObjectMarkerOutOfCoreWorker::estimate(
                640,
                360,
                PixelFormat::Rgba8,
                ObjectMarkerConfig::default(),
                false,
                &invalid_options,
            ),
            Err(ObjectMarkerOutOfCoreSessionError::InvalidInput)
        ));
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn resident_candidate_estimate_is_independent_of_paged_watershed_page_shape() {
        let directory = std::env::temp_dir().join(format!(
            "motionforge-ooc-resident-4k-plan-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let options = ObjectMarkerOutOfCoreOptions {
            page_width: 128,
            page_height: 128,
            page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
            watershed_page_shape: Some(ObjectMarkerWatershedPageShape::new(2048, 2048)),
            scratch_directory: directory.clone(),
            maximum_scratch_payload_bytes: u64::MAX,
            maximum_host_payload_bytes: u64::MAX,
            maximum_gpu_payload_bytes: u64::MAX,
            maximum_transfer_staging_bytes: u64::MAX,
            maximum_contour_scratch_bytes: u64::MAX,
            maximum_contour_result_bytes: u64::MAX,
            maximum_total_known_payload_bytes: u64::MAX,
            shared_resource_budget: None,
            scratch_io_counts: None,
        };
        let paged_estimate = ObjectMarkerOutOfCoreWorker::estimate(
            3840,
            2160,
            PixelFormat::Rgba8,
            ObjectMarkerConfig::default(),
            false,
            &options,
        )
        .unwrap();

        let resident_estimate = ObjectMarkerOutOfCoreWorker::estimate_resident_candidate(
            3840,
            2160,
            &options,
            paged_estimate,
            4,
            1,
        )
        .unwrap();

        assert!(resident_estimate.gpu_bytes > 0);
        assert!(resident_estimate.transfer_staging_bytes > 0);
        assert!(resident_estimate.total_known_payload_bytes > 0);
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[test]
    fn full_frame_hybrid_host_peak_covers_live_upload_replay_readback_and_output() {
        let required = full_frame_hybrid_host_peak_bytes(100, 120, 64, 50, 0).unwrap();

        assert_eq!(required, 540);
        assert_eq!(
            full_frame_hybrid_host_peak_bytes(100, 120, 64, 50, 2_000).unwrap(),
            2_220
        );
        assert_eq!(
            full_frame_hybrid_host_peak_bytes(100, 10, 0, 1_000, 0).unwrap(),
            1_200,
            "selector masks must be included in the materialization peak"
        );
        assert!(matches!(
            full_frame_hybrid_host_peak_bytes(u64::MAX, 1, 1, 0, 0),
            Err(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)
        ));
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[test]
    fn full_frame_hybrid_profile_workspace_uses_packed_rows() {
        assert_eq!(
            full_frame_hybrid_profile_workspace_bytes(3840, 2160).unwrap(),
            9_331_200
        );
        assert_eq!(
            full_frame_hybrid_profile_workspace_bytes(1920, 1080).unwrap(),
            2_332_800
        );
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[test]
    fn full_frame_hybrid_selector_profile_matches_scalar_reference_at_word_boundaries() {
        for width in [1_u32, 7, 63, 64, 65, 127] {
            for height in [3_u32, 5, 7] {
                let mut rgba = vec![0_u8; width as usize * height as usize * 4];
                for y in 0..height {
                    for x in 0..width {
                        let foreground = (x + y).is_multiple_of(2);
                        let pixel = if foreground {
                            [0, 179, 0, ((x * 31 + y * 47) % 256) as u8]
                        } else {
                            [0, 178, 0, ((x * 17 + y * 23) % 256) as u8]
                        };
                        let offset = ((y * width + x) * 4) as usize;
                        rgba[offset..offset + 4].copy_from_slice(&pixel);
                    }
                }

                let actual = full_frame_hybrid_profile(&rgba, width, height).unwrap();
                let expected = scalar_full_frame_hybrid_profile(&rgba, width, height);
                assert_eq!(
                    actual, expected,
                    "selector profile mismatch at {width}x{height}"
                );
            }
        }
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[test]
    fn rejected_profile_materializes_exact_scalar_opened_mask() {
        let width = 127_u32;
        let height = 7_u32;
        let rgba = profile_fixture(width, height, |x, _y| x % 3 == 0);
        let actual = full_frame_hybrid_profile(&rgba, width, height).unwrap();
        let expected = scalar_full_frame_hybrid_profile(&rgba, width, height);
        assert_eq!(
            classify_full_frame_hybrid_profile(actual.clone()),
            FullFrameHybridProfileClass::Unknown
        );
        assert_eq!(actual, expected);
        assert!(actual.opened_mask.is_some());
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[test]
    fn full_frame_profile_checks_cancellation_during_row_scans() {
        let width = 127_u32;
        let height = 7_u32;
        let rgba = profile_fixture(width, height, |x, _| x % 3 == 0);
        let mut checks = 0;
        let result = full_frame_hybrid_profile_with_cancellation(&rgba, width, height, || {
            checks += 1;
            checks == 2
        });
        assert!(matches!(
            result,
            Err(ObjectMarkerOutOfCoreSessionError::Cancelled)
        ));
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[test]
    fn prepared_mask_cancellation_remains_typed_at_the_session_boundary() {
        let error = PreparedMarkerError::Mask(
            fluxen_algorithms::ObjectMarkerOutOfCoreMaskError::Cancelled {
                phase: fluxen_algorithms::ObjectMarkerOutOfCoreMaskPhase::EmitPages,
            },
        );
        assert!(matches!(
            map_prepared_error(error),
            ObjectMarkerOutOfCoreSessionError::Cancelled
        ));
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[test]
    fn rejected_profile_mask_matches_out_of_core_mask_plan() {
        const WIDTH: u32 = 127;
        const HEIGHT: u32 = 7;
        let rgba = profile_fixture(WIDTH, HEIGHT, |x, _| x % 3 == 0);
        let profile = full_frame_hybrid_profile(&rgba, WIDTH, HEIGHT).unwrap();
        assert_eq!(
            classify_full_frame_hybrid_profile(profile.clone()),
            FullFrameHybridProfileClass::Unknown
        );
        let actual = profile.opened_mask.unwrap();

        static NEXT_DIRECTORY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-selector-mask-oracle-{}-{}",
            std::process::id(),
            NEXT_DIRECTORY.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir(&directory).unwrap();
        let config = ObjectMarkerConfig::default();
        let page_width = 64;
        let page_height = 4;
        let estimate = estimate_prepared_marker_inputs(
            WIDTH,
            HEIGHT,
            page_width,
            page_height,
            PixelFormat::Rgba8,
            config,
        )
        .unwrap();
        let mut replay = ReplayFrameSource {
            bytes: rgba,
            width: WIDTH,
            page_width,
            page_height,
        };
        let cancellation = CancellationToken::new();
        let mut raw_source = RawSource {
            source: &mut replay,
            cancellation: &cancellation,
        };
        let mut prepared = prepare_marker_inputs(
            &mut raw_source,
            WIDTH,
            HEIGHT,
            PixelFormat::Rgba8,
            config,
            PreparedMarkerOptions {
                page_width,
                page_height,
                page_order: ObjectMarkerOutOfCorePageOrder::Reverse,
                scratch_directory: &directory,
                maximum_scratch_bytes: estimate.scratch_bytes,
                maximum_page_working_bytes: estimate.page_working_bytes,
                scratch_io_counts: None,
            },
            |_| false,
        )
        .unwrap();
        assert_eq!(prepared.mask_page([0, 0], [WIDTH, HEIGHT]).unwrap(), actual);
        prepared.try_cleanup().unwrap();
        std::fs::remove_dir(directory).unwrap();
    }

    #[cfg(feature = "internal-candidate-tests")]
    fn scalar_full_frame_hybrid_profile(
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> FullFrameHybridProfile {
        let width = width as usize;
        let height = height as usize;
        let pixel_count = width * height;
        let mut threshold = vec![0_u8; pixel_count];
        for (index, pixel) in rgba.chunks_exact(4).enumerate() {
            let weighted = f32::from(pixel[0]) * 54.0
                + f32::from(pixel[1]) * 183.0
                + f32::from(pixel[2]) * 19.0;
            threshold[index] = u8::from((weighted / 256.0 + 0.5).floor() >= 128.0);
        }

        let raw_foreground_count = threshold.iter().filter(|&&value| value != 0).count() as u128;
        let pixels = pixel_count as u128;
        let raw_density_supported = (raw_foreground_count * 100 >= pixels
            && raw_foreground_count * 100 <= pixels * 20)
            || (raw_foreground_count * 100 >= pixels * 40
                && raw_foreground_count * 100 <= pixels * 60)
            || (raw_foreground_count * 100 >= pixels * 60
                && raw_foreground_count * 100 <= pixels * 75)
            || (raw_foreground_count * 100 >= pixels * 80
                && raw_foreground_count * 100 <= pixels * 99);
        if !raw_density_supported {
            return FullFrameHybridProfile {
                pixel_count: pixel_count as u64,
                foreground_count: 0,
                maximum_horizontal_runs: 0,
                opened_mask: Some(scalar_opened_mask(&threshold, width, height)),
            };
        }

        let mut eroded = vec![0_u8; pixel_count];
        for y in 0..height {
            for x in 0..width {
                let left = x.saturating_sub(1);
                let right = (x + 1).min(width - 1);
                let above = y.saturating_sub(1);
                let below = (y + 1).min(height - 1);
                let index = y * width + x;
                eroded[index] = u8::from(
                    threshold[index] != 0
                        && threshold[y * width + left] != 0
                        && threshold[y * width + right] != 0
                        && threshold[above * width + x] != 0
                        && threshold[below * width + x] != 0,
                );
            }
        }

        let mut foreground_count = 0_u64;
        let mut maximum_horizontal_runs = 0_u32;
        for y in 0..height {
            let above = y.saturating_sub(1);
            let below = (y + 1).min(height - 1);
            let mut runs = 0_u32;
            let mut previous_foreground = false;
            for x in 0..width {
                let left = x.saturating_sub(1);
                let right = (x + 1).min(width - 1);
                let foreground = eroded[y * width + x] != 0
                    || eroded[y * width + left] != 0
                    || eroded[y * width + right] != 0
                    || eroded[above * width + x] != 0
                    || eroded[below * width + x] != 0;
                foreground_count += u64::from(foreground);
                if foreground && !previous_foreground {
                    runs += 1;
                }
                previous_foreground = foreground;
            }
            maximum_horizontal_runs = maximum_horizontal_runs.max(runs);
        }

        FullFrameHybridProfile {
            pixel_count: pixel_count as u64,
            foreground_count,
            maximum_horizontal_runs,
            opened_mask: None,
        }
    }

    #[cfg(feature = "internal-candidate-tests")]
    fn scalar_opened_mask(threshold: &[u8], width: usize, height: usize) -> Vec<u8> {
        let mut eroded = vec![0_u8; threshold.len()];
        for y in 0..height {
            for x in 0..width {
                let left = x.saturating_sub(1);
                let right = (x + 1).min(width - 1);
                let above = y.saturating_sub(1);
                let below = (y + 1).min(height - 1);
                let index = y * width + x;
                eroded[index] = u8::from(
                    threshold[index] != 0
                        && threshold[y * width + left] != 0
                        && threshold[y * width + right] != 0
                        && threshold[above * width + x] != 0
                        && threshold[below * width + x] != 0,
                );
            }
        }
        let mut opened = vec![0_u8; threshold.len()];
        for y in 0..height {
            for x in 0..width {
                let left = x.saturating_sub(1);
                let right = (x + 1).min(width - 1);
                let above = y.saturating_sub(1);
                let below = (y + 1).min(height - 1);
                let index = y * width + x;
                opened[index] = u8::from(
                    eroded[index] != 0
                        || eroded[y * width + left] != 0
                        || eroded[y * width + right] != 0
                        || eroded[above * width + x] != 0
                        || eroded[below * width + x] != 0,
                );
            }
        }
        opened
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[test]
    fn full_frame_hybrid_selector_uses_the_effective_mask_profile() {
        let (width, height) = (96, 72);
        let sparse = profile_fixture(width, height, |x, y| {
            ((8..24).contains(&x) && (8..24).contains(&y))
                || ((68..84).contains(&x) && (44..60).contains(&y))
        });
        let checkerboard =
            profile_fixture(width, height, |x, y| ((x / 8) + (y / 8)).is_multiple_of(2));
        let long_path = profile_fixture(width, height, |x, y| {
            let band = 4;
            let pitch = band * 3;
            let lane = y / pitch;
            let lane_y = y % pitch;
            if lane_y < band && lane < height / pitch {
                true
            } else if lane < height / pitch {
                if lane.is_multiple_of(2) {
                    x < band
                } else {
                    x + band >= width
                }
            } else {
                false
            }
        });
        let unknown = profile_fixture(width, height, |x, y| (x + y).is_multiple_of(2));

        let sparse_profile = full_frame_hybrid_profile(&sparse, width, height).unwrap();
        let checkerboard_profile = full_frame_hybrid_profile(&checkerboard, width, height).unwrap();
        let long_path_profile = full_frame_hybrid_profile(&long_path, width, height).unwrap();
        let unknown_profile = full_frame_hybrid_profile(&unknown, width, height).unwrap();
        let long_path_profile_debug = format!("{long_path_profile:?}");

        assert_eq!(
            classify_full_frame_hybrid_profile(sparse_profile),
            FullFrameHybridProfileClass::Sparse
        );
        assert_eq!(
            classify_full_frame_hybrid_profile(checkerboard_profile),
            FullFrameHybridProfileClass::Checkerboard
        );
        assert_eq!(
            classify_full_frame_hybrid_profile(long_path_profile),
            FullFrameHybridProfileClass::Unknown,
            "the measured long-path topology must stay on the paged route: {long_path_profile_debug}"
        );
        assert_eq!(
            classify_full_frame_hybrid_profile(unknown_profile),
            FullFrameHybridProfileClass::Unknown,
            "unmeasured geometries must fail closed"
        );
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[test]
    fn full_frame_hybrid_selector_classifies_the_measured_4k_topologies() {
        const WIDTH: u32 = 3840;
        const HEIGHT: u32 = 2160;

        let sparse = profile_fixture(WIDTH, HEIGHT, |x, y| {
            [0.32_f32, 0.68].iter().any(|center_x| {
                let dx = x as f32 / WIDTH as f32 - center_x;
                let dy = y as f32 / HEIGHT as f32 - 0.5;
                dx * dx + dy * dy < 0.055_f32.powi(2)
            })
        });
        assert_eq!(
            classify_full_frame_hybrid_profile(
                full_frame_hybrid_profile(&sparse, WIDTH, HEIGHT).unwrap()
            ),
            FullFrameHybridProfileClass::Sparse
        );
        drop(sparse);

        let checkerboard =
            profile_fixture(WIDTH, HEIGHT, |x, y| ((x / 8) + (y / 8)).is_multiple_of(2));
        assert_eq!(
            classify_full_frame_hybrid_profile(
                full_frame_hybrid_profile(&checkerboard, WIDTH, HEIGHT).unwrap()
            ),
            FullFrameHybridProfileClass::Checkerboard
        );
        drop(checkerboard);

        let long_path = profile_fixture(WIDTH, HEIGHT, |x, y| {
            let band = 8;
            let pitch = band * 3;
            let lane = y / pitch;
            let lane_y = y % pitch;
            if lane_y < band && lane < HEIGHT / pitch {
                true
            } else if lane < HEIGHT / pitch {
                if lane.is_multiple_of(2) {
                    x < band
                } else {
                    x + band >= WIDTH
                }
            } else {
                false
            }
        });
        assert_eq!(
            classify_full_frame_hybrid_profile(
                full_frame_hybrid_profile(&long_path, WIDTH, HEIGHT).unwrap()
            ),
            FullFrameHybridProfileClass::Unknown
        );
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[test]
    fn full_frame_hybrid_selector_classifies_the_measured_1080p_topologies() {
        const WIDTH: u32 = 1920;
        const HEIGHT: u32 = 1080;

        let sparse = profile_fixture(WIDTH, HEIGHT, |x, y| {
            [0.32_f32, 0.68].iter().any(|center_x| {
                let dx = x as f32 / WIDTH as f32 - center_x;
                let dy = y as f32 / HEIGHT as f32 - 0.5;
                dx * dx + dy * dy < 0.055_f32.powi(2)
            })
        });
        assert_eq!(
            classify_full_frame_hybrid_profile(
                full_frame_hybrid_profile(&sparse, WIDTH, HEIGHT).unwrap()
            ),
            FullFrameHybridProfileClass::Sparse
        );

        let dense = profile_fixture(WIDTH, HEIGHT, |x, y| {
            x > WIDTH / 32 && y > HEIGHT / 32 && x + WIDTH / 32 < WIDTH && y + HEIGHT / 32 < HEIGHT
        });
        assert_eq!(
            classify_full_frame_hybrid_profile(
                full_frame_hybrid_profile(&dense, WIDTH, HEIGHT).unwrap()
            ),
            FullFrameHybridProfileClass::Dense
        );

        let cell_width = (WIDTH / 12).max(8).min(WIDTH.max(1));
        let cell_height = (HEIGHT / 8).max(8).min(HEIGHT.max(1));
        let fragmented = profile_fixture(WIDTH, HEIGHT, |x, y| {
            !((x / cell_width + 2 * (y / cell_height)).is_multiple_of(3))
        });
        assert_eq!(
            classify_full_frame_hybrid_profile(
                full_frame_hybrid_profile(&fragmented, WIDTH, HEIGHT).unwrap()
            ),
            FullFrameHybridProfileClass::Fragmented
        );

        let checkerboard =
            profile_fixture(WIDTH, HEIGHT, |x, y| ((x / 8) + (y / 8)).is_multiple_of(2));
        assert_eq!(
            classify_full_frame_hybrid_profile(
                full_frame_hybrid_profile(&checkerboard, WIDTH, HEIGHT).unwrap()
            ),
            FullFrameHybridProfileClass::Checkerboard
        );

        let band = 4;
        let pitch = band * 3;
        let long_path = profile_fixture(WIDTH, HEIGHT, |x, y| {
            let lane = y / pitch;
            let lane_y = y % pitch;
            if lane_y < band && lane < HEIGHT / pitch {
                true
            } else if lane < HEIGHT / pitch {
                if lane.is_multiple_of(2) {
                    x < band
                } else {
                    x + band >= WIDTH
                }
            } else {
                false
            }
        });
        assert_eq!(
            classify_full_frame_hybrid_profile(
                full_frame_hybrid_profile(&long_path, WIDTH, HEIGHT).unwrap()
            ),
            FullFrameHybridProfileClass::Unknown
        );
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[test]
    fn full_frame_hybrid_selector_profiles_dense_and_fragmented_4k_inputs() {
        const WIDTH: u32 = 3840;
        const HEIGHT: u32 = 2160;

        let dense = profile_fixture(WIDTH, HEIGHT, |x, y| {
            x > WIDTH / 32 && y > HEIGHT / 32 && x + WIDTH / 32 < WIDTH && y + HEIGHT / 32 < HEIGHT
        });
        let dense_profile = full_frame_hybrid_profile(&dense, WIDTH, HEIGHT).unwrap();
        assert!(
            u128::from(dense_profile.foreground_count) * 100
                >= u128::from(dense_profile.pixel_count) * 80,
            "the exact dense benchmark fixture must produce a high-density effective mask: {dense_profile:?}"
        );
        assert!(
            dense_profile.maximum_horizontal_runs <= 2,
            "the dense fixture must remain a low-run profile: {dense_profile:?}"
        );
        assert_eq!(
            classify_full_frame_hybrid_profile(dense_profile),
            FullFrameHybridProfileClass::Dense
        );
        drop(dense);

        let cell_width = (WIDTH / 12).max(8).min(WIDTH.max(1));
        let cell_height = (HEIGHT / 8).max(8).min(HEIGHT.max(1));
        let fragmented = profile_fixture(WIDTH, HEIGHT, |x, y| {
            !((x / cell_width + 2 * (y / cell_height)).is_multiple_of(3))
        });
        let fragmented_profile = full_frame_hybrid_profile(&fragmented, WIDTH, HEIGHT).unwrap();
        assert!(
            (60..=75).contains(
                &(u128::from(fragmented_profile.foreground_count) * 100
                    / u128::from(fragmented_profile.pixel_count))
            ),
            "the exact fragmented benchmark fixture must produce a mid-high-density effective mask: {fragmented_profile:?}"
        );
        assert!(
            (3..=8).contains(&fragmented_profile.maximum_horizontal_runs),
            "the fragmented fixture must have a bounded multi-run profile: {fragmented_profile:?}"
        );
        assert_eq!(
            classify_full_frame_hybrid_profile(fragmented_profile),
            FullFrameHybridProfileClass::Fragmented
        );

        let striped = profile_fixture(WIDTH, HEIGHT, |x, _| x % 10 < 7);
        assert_eq!(
            classify_full_frame_hybrid_profile(
                full_frame_hybrid_profile(&striped, WIDTH, HEIGHT).unwrap()
            ),
            FullFrameHybridProfileClass::Unknown,
            "high-density long bands must not enter the fragmented route"
        );
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[test]
    fn full_frame_hybrid_route_keeps_new_classes_on_the_measured_page_shape() {
        let options = ObjectMarkerOutOfCoreOptions {
            page_width: 480,
            page_height: 64,
            page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
            watershed_page_shape: Some(ObjectMarkerWatershedPageShape::new(2048, 2048)),
            scratch_directory: PathBuf::new(),
            maximum_scratch_payload_bytes: u64::MAX,
            maximum_host_payload_bytes: u64::MAX,
            maximum_gpu_payload_bytes: u64::MAX,
            maximum_transfer_staging_bytes: u64::MAX,
            maximum_contour_scratch_bytes: u64::MAX,
            maximum_contour_result_bytes: u64::MAX,
            maximum_total_known_payload_bytes: u64::MAX,
            shared_resource_budget: None,
            scratch_io_counts: None,
        };
        for profile_class in [
            FullFrameHybridProfileClass::Dense,
            FullFrameHybridProfileClass::Fragmented,
        ] {
            assert!(should_route_full_frame_hybrid_profile(
                profile_class,
                &options
            ));
            assert!(
                !should_route_full_frame_hybrid_profile(
                    profile_class,
                    &ObjectMarkerOutOfCoreOptions {
                        page_width: 128,
                        page_height: 128,
                        ..options.clone()
                    }
                ),
                "new topology classes have evidence only for 480x64 pages"
            );
        }
        for profile_class in [
            FullFrameHybridProfileClass::Sparse,
            FullFrameHybridProfileClass::Checkerboard,
        ] {
            assert!(should_route_full_frame_hybrid_profile(
                profile_class,
                &options
            ));
            assert!(should_route_full_frame_hybrid_profile(
                profile_class,
                &ObjectMarkerOutOfCoreOptions {
                    page_width: 128,
                    page_height: 128,
                    ..options.clone()
                }
            ));
        }
        assert!(!should_route_full_frame_hybrid_profile(
            FullFrameHybridProfileClass::Unknown,
            &options
        ));
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[test]
    fn automatic_full_frame_hybrid_scope_fails_closed_outside_measured_configuration() {
        let options = ObjectMarkerOutOfCoreOptions {
            page_width: 480,
            page_height: 64,
            page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
            watershed_page_shape: Some(ObjectMarkerWatershedPageShape::new(2048, 2048)),
            scratch_directory: PathBuf::new(),
            maximum_scratch_payload_bytes: u64::MAX,
            maximum_host_payload_bytes: u64::MAX,
            maximum_gpu_payload_bytes: u64::MAX,
            maximum_transfer_staging_bytes: u64::MAX,
            maximum_contour_scratch_bytes: u64::MAX,
            maximum_contour_result_bytes: u64::MAX,
            maximum_total_known_payload_bytes: u64::MAX,
            shared_resource_budget: None,
            scratch_io_counts: None,
        };
        let config = ObjectMarkerConfig::default();

        assert!(should_profile_full_frame_hybrid(
            3840,
            2160,
            PixelFormat::Rgba8,
            config,
            &options,
        ));
        assert!(should_profile_full_frame_hybrid(
            1920,
            1080,
            PixelFormat::Rgba8,
            config,
            &ObjectMarkerOutOfCoreOptions {
                watershed_page_shape: Some(ObjectMarkerWatershedPageShape::new(1920, 1080)),
                ..options.clone()
            },
        ));
        assert!(!should_profile_full_frame_hybrid(
            1920,
            1080,
            PixelFormat::Rgba8,
            config,
            &options,
        ));
        assert!(!should_profile_full_frame_hybrid(
            1920,
            1080,
            PixelFormat::Rgba8,
            config,
            &ObjectMarkerOutOfCoreOptions {
                page_width: 128,
                page_height: 128,
                ..options.clone()
            },
        ));
        assert!(should_profile_full_frame_hybrid(
            3840,
            2160,
            PixelFormat::Rgba8,
            config,
            &ObjectMarkerOutOfCoreOptions {
                page_width: 128,
                page_height: 128,
                ..options.clone()
            },
        ));
        assert!(!should_profile_full_frame_hybrid(
            3840,
            2160,
            PixelFormat::Rgba16,
            config,
            &options,
        ));
        assert!(!should_profile_full_frame_hybrid(
            1920,
            1080,
            PixelFormat::Rgba8,
            config,
            &ObjectMarkerOutOfCoreOptions {
                page_order: ObjectMarkerOutOfCorePageOrder::Reverse,
                ..options.clone()
            },
        ));
        assert!(!should_profile_full_frame_hybrid(
            3840,
            2160,
            PixelFormat::Rgba8,
            ObjectMarkerConfig {
                threshold: 127,
                ..config
            },
            &options,
        ));
        assert!(!should_profile_full_frame_hybrid(
            3840,
            2160,
            PixelFormat::Rgba8,
            config,
            &ObjectMarkerOutOfCoreOptions {
                page_width: 256,
                ..options.clone()
            },
        ));
        assert!(!should_profile_full_frame_hybrid(
            3840,
            2160,
            PixelFormat::Rgba8,
            config,
            &ObjectMarkerOutOfCoreOptions {
                watershed_page_shape: None,
                ..options.clone()
            },
        ));
        assert!(should_profile_full_frame_hybrid(
            3840,
            2160,
            PixelFormat::Rgba8,
            config,
            &ObjectMarkerOutOfCoreOptions {
                scratch_io_counts: Some(ScratchIoByteCounts::default()),
                ..options
            },
        ));
    }

    #[cfg(feature = "internal-candidate-tests")]
    fn profile_fixture(width: u32, height: u32, foreground: impl Fn(u32, u32) -> bool) -> Vec<u8> {
        let mut rgba = vec![0_u8; width as usize * height as usize * 4];
        for y in 0..height {
            for x in 0..width {
                let value = if foreground(x, y) { 255 } else { 0 };
                let offset = ((y * width + x) * 4) as usize;
                rgba[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
            }
        }
        rgba
    }

    #[cfg(feature = "internal-candidate-tests")]
    #[test]
    fn full_frame_hybrid_gpu_peak_includes_runtime_execution_resources() {
        let descriptor = FrameDesc {
            image: TextureDesc::rgba8_2d(64, 64, TextureUsage::SAMPLED | TextureUsage::COPY_DST),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        let (_, _, plan) = full_frame_candidate_plan(descriptor, ObjectMarkerConfig::default())
            .expect("build full-frame candidate plan");
        let base = plan
            .known_payload_estimate()
            .expect("base payload estimate");
        let execution = plan
            .known_execution_payload_estimate(&[])
            .expect("execution payload estimate");

        assert!(
            execution.total_bytes > base.total_bytes,
            "the candidate runtime-repeat plan must account for resources beyond static payload"
        );
        assert_eq!(
            full_frame_hybrid_gpu_peak_bytes(&plan).expect("hybrid GPU peak"),
            execution.total_bytes
        );
    }

    #[test]
    fn progress_updates_publish_phase_and_counters_as_one_snapshot() {
        let progress = Arc::new(WorkerProgress {
            snapshot: Mutex::new(ObjectMarkerOutOfCoreEvent::Progress {
                phase: ObjectMarkerOutOfCorePhase::ThresholdAndOpening,
                completed_pages: 11,
                total_pages: 11,
            }),
        });
        let snapshot_guard = progress.snapshot.lock().unwrap();
        let (started_sender, started_receiver) = mpsc::channel();
        let (finished_sender, finished_receiver) = mpsc::channel();
        let writer_progress = progress.clone();
        let writer = std::thread::spawn(move || {
            started_sender.send(()).unwrap();
            writer_progress.set(ObjectMarkerOutOfCorePhase::Distance, 0, 29);
            finished_sender.send(()).unwrap();
        });

        started_receiver.recv().unwrap();
        assert!(finished_receiver.try_recv().is_err());
        drop(snapshot_guard);
        finished_receiver.recv().unwrap();
        writer.join().unwrap();

        assert_eq!(
            progress.snapshot(),
            ObjectMarkerOutOfCoreEvent::Progress {
                phase: ObjectMarkerOutOfCorePhase::Distance,
                completed_pages: 0,
                total_pages: 29,
            }
        );
    }

    #[test]
    fn prepared_pipeline_progress_is_idempotent_within_stages_and_advances_at_boundaries() {
        let progress = WorkerProgress {
            snapshot: Mutex::new(ObjectMarkerOutOfCoreEvent::Progress {
                phase: ObjectMarkerOutOfCorePhase::ThresholdAndOpening,
                completed_pages: 0,
                total_pages: 4,
            }),
        };
        assert_eq!(
            progress.snapshot(),
            ObjectMarkerOutOfCoreEvent::Progress {
                phase: ObjectMarkerOutOfCorePhase::ThresholdAndOpening,
                completed_pages: 0,
                total_pages: 4,
            }
        );

        update_prepared_stage_progress(&progress, PreparedMarkerPhase::ThresholdAndOpening, 4);
        progress.set(ObjectMarkerOutOfCorePhase::ThresholdAndOpening, 2, 4);
        update_prepared_stage_progress(&progress, PreparedMarkerPhase::ThresholdAndOpening, 4);
        assert_eq!(
            progress.snapshot(),
            ObjectMarkerOutOfCoreEvent::Progress {
                phase: ObjectMarkerOutOfCorePhase::ThresholdAndOpening,
                completed_pages: 2,
                total_pages: 4,
            },
            "same-stage cancellation probes must not reset progress"
        );

        for (completed_phase, next_stage, next_phase) in [
            (
                ObjectMarkerOutOfCorePhase::ThresholdAndOpening,
                PreparedMarkerPhase::Distance,
                ObjectMarkerOutOfCorePhase::Distance,
            ),
            (
                ObjectMarkerOutOfCorePhase::Distance,
                PreparedMarkerPhase::GaussianAndPeaks,
                ObjectMarkerOutOfCorePhase::GaussianAndPeaks,
            ),
            (
                ObjectMarkerOutOfCorePhase::GaussianAndPeaks,
                PreparedMarkerPhase::Components,
                ObjectMarkerOutOfCorePhase::Components,
            ),
            (
                ObjectMarkerOutOfCorePhase::Components,
                PreparedMarkerPhase::MarkerFallback,
                ObjectMarkerOutOfCorePhase::MarkerFallback,
            ),
            (
                ObjectMarkerOutOfCorePhase::MarkerFallback,
                PreparedMarkerPhase::MarkerComponents,
                ObjectMarkerOutOfCorePhase::MarkerComponents,
            ),
            (
                ObjectMarkerOutOfCorePhase::MarkerComponents,
                PreparedMarkerPhase::WatershedInitialization,
                ObjectMarkerOutOfCorePhase::WatershedInitialization,
            ),
        ] {
            progress.complete_current_phase();
            assert_eq!(
                progress.snapshot(),
                ObjectMarkerOutOfCoreEvent::Progress {
                    phase: completed_phase,
                    completed_pages: 4,
                    total_pages: 4,
                }
            );
            update_prepared_stage_progress(&progress, next_stage, 4);
            assert_eq!(
                progress.snapshot(),
                ObjectMarkerOutOfCoreEvent::Progress {
                    phase: next_phase,
                    completed_pages: 0,
                    total_pages: 4,
                }
            );
        }

        update_prepared_stage_progress(&progress, PreparedMarkerPhase::WatershedInitialization, 4);
        progress.transition_to(ObjectMarkerOutOfCorePhase::Watershed, 32);
        progress.set(ObjectMarkerOutOfCorePhase::Watershed, 7, 32);
        progress.set(ObjectMarkerOutOfCorePhase::Watershed, 19, 32);
        progress.set(ObjectMarkerOutOfCorePhase::Watershed, 19, 19);
        assert_eq!(
            progress.snapshot(),
            ObjectMarkerOutOfCoreEvent::Progress {
                phase: ObjectMarkerOutOfCorePhase::Watershed,
                completed_pages: 19,
                total_pages: 19,
            }
        );
        progress.transition_to(ObjectMarkerOutOfCorePhase::LabelOutput, 4);
        assert_eq!(
            progress.snapshot(),
            ObjectMarkerOutOfCoreEvent::Progress {
                phase: ObjectMarkerOutOfCorePhase::LabelOutput,
                completed_pages: 0,
                total_pages: 4,
            }
        );
    }

    #[test]
    fn contour_host_quota_tracks_one_streamed_ring_while_result_quota_is_cumulative() {
        const WIDTH: u32 = 4097;
        static NEXT_DIRECTORY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-ooc-contour-estimate-{}-{}",
            std::process::id(),
            NEXT_DIRECTORY.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let options = ObjectMarkerOutOfCoreOptions {
            page_width: 16,
            page_height: 16,
            page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
            watershed_page_shape: None,
            scratch_directory: directory.clone(),
            maximum_scratch_payload_bytes: u64::MAX,
            maximum_host_payload_bytes: u64::MAX,
            maximum_gpu_payload_bytes: u64::MAX,
            maximum_transfer_staging_bytes: u64::MAX,
            maximum_contour_scratch_bytes: u64::MAX,
            maximum_contour_result_bytes: u64::MAX,
            maximum_total_known_payload_bytes: u64::MAX,
            shared_resource_budget: None,
            scratch_io_counts: None,
        };
        let estimate = ObjectMarkerOutOfCoreWorker::estimate(
            WIDTH,
            1,
            PixelFormat::Rgba8,
            ObjectMarkerConfig::default(),
            true,
            &options,
        )
        .unwrap();

        let mut stitcher = ContourEdgeStitcher::new(
            WIDTH,
            1,
            1,
            1,
            ContourStitchBudget {
                scratch_bytes: u64::MAX,
                result_bytes: u64::MAX,
            },
        )
        .unwrap();
        let mut ring_count = 0;
        let mut cumulative_ring_bytes = 0_u64;
        let mut largest_ring_bytes = 0_u64;
        for x in 0..WIDTH {
            let records = if x % 2 == 0 {
                [0, 1, 2, 3]
                    .map(|direction| ContourEdgeRecord {
                        edge: ContourEdgeIdentity { x, y: 0, direction },
                        label: None,
                    })
                    .to_vec()
            } else {
                Vec::new()
            };
            stitcher.push_page([x, 0], [1, 1], &records).unwrap();
        }
        stitcher
            .finish_with(|ring| {
                ring_count += 1;
                let bytes = (std::mem::size_of::<StitchedContourRing>() as u64)
                    + (ring.vertices.len() as u64
                        * std::mem::size_of::<fluxen_algorithms::StitchedContourPoint>() as u64);
                cumulative_ring_bytes += bytes;
                largest_ring_bytes = largest_ring_bytes.max(bytes);
                Ok::<(), ()>(())
            })
            .unwrap();
        assert_eq!(ring_count, WIDTH.div_ceil(2));
        assert!(cumulative_ring_bytes > largest_ring_bytes);
        assert!(
            estimate.host_bytes < estimate.contour_result_bytes,
            "estimate={estimate:?}"
        );
        assert!(estimate.contour_result_bytes >= cumulative_ring_bytes);

        let mut exact = options.clone();
        exact.maximum_scratch_payload_bytes = estimate.scratch_bytes;
        exact.maximum_host_payload_bytes = estimate.host_bytes;
        exact.maximum_gpu_payload_bytes = estimate.gpu_bytes;
        exact.maximum_transfer_staging_bytes = estimate.transfer_staging_bytes;
        exact.maximum_contour_scratch_bytes = estimate.contour_scratch_bytes;
        exact.maximum_contour_result_bytes = estimate.contour_result_bytes;
        assert!(
            ObjectMarkerOutOfCoreWorker::estimate(
                WIDTH,
                1,
                PixelFormat::Rgba8,
                ObjectMarkerConfig::default(),
                true,
                &exact,
            )
            .is_ok()
        );

        let mut one_byte_under_host = exact.clone();
        one_byte_under_host.maximum_host_payload_bytes -= 1;
        assert!(matches!(
            ObjectMarkerOutOfCoreWorker::estimate(
                WIDTH,
                1,
                PixelFormat::Rgba8,
                ObjectMarkerConfig::default(),
                true,
                &one_byte_under_host,
            ),
            Err(ObjectMarkerOutOfCoreSessionError::BudgetExceeded {
                kind: ObjectMarkerOutOfCoreBudgetKind::HostWorkingSet,
                ..
            })
        ));

        let mut one_byte_under_result = exact.clone();
        one_byte_under_result.maximum_contour_result_bytes -= 1;
        assert!(matches!(
            ObjectMarkerOutOfCoreWorker::estimate(
                WIDTH,
                1,
                PixelFormat::Rgba8,
                ObjectMarkerConfig::default(),
                true,
                &one_byte_under_result,
            ),
            Err(ObjectMarkerOutOfCoreSessionError::BudgetExceeded {
                kind: ObjectMarkerOutOfCoreBudgetKind::ContourResult,
                ..
            })
        ));
        std::fs::remove_dir_all(directory).unwrap();
    }
}

#[cfg(test)]
mod shared_resource_budget_tests {
    use super::{ObjectMarkerOutOfCoreResourceBudget, ObjectMarkerOutOfCoreSessionError};

    #[test]
    fn shared_resource_budget_admits_exact_limit_and_releases_dropped_reservations() {
        let budget = ObjectMarkerOutOfCoreResourceBudget::new(64);
        let reservation = budget.reserve(64).unwrap();
        assert_eq!(budget.reserved_bytes(), 64);
        assert!(matches!(
            budget.reserve(1),
            Err(
                ObjectMarkerOutOfCoreSessionError::SharedResourceBudgetExceeded {
                    maximum_bytes: 64,
                    reserved_bytes: 64,
                    requested_bytes: 1,
                }
            )
        ));
        drop(reservation);
        assert_eq!(budget.reserved_bytes(), 0);
        drop(budget.reserve(64).unwrap());
        assert_eq!(budget.reserved_bytes(), 0);
    }

    #[test]
    fn shared_resource_budget_concurrent_reservations_never_overcommit() {
        use std::sync::{
            Arc, Barrier,
            atomic::{AtomicUsize, Ordering},
        };

        const WORKERS: usize = 24;
        const RESERVATION_BYTES: u64 = 7;
        const LIMIT_BYTES: u64 = 70;
        let budget = ObjectMarkerOutOfCoreResourceBudget::new(LIMIT_BYTES);
        let barrier = Arc::new(Barrier::new(WORKERS + 1));
        let release = Arc::new(Barrier::new(WORKERS + 1));
        let admitted = Arc::new(AtomicUsize::new(0));
        let workers: Vec<_> = (0..WORKERS)
            .map(|_| {
                let budget = budget.clone();
                let barrier = Arc::clone(&barrier);
                let release = Arc::clone(&release);
                let admitted = Arc::clone(&admitted);
                std::thread::spawn(move || {
                    let reservation = budget.reserve(RESERVATION_BYTES).ok();
                    if reservation.is_some() {
                        admitted.fetch_add(1, Ordering::Relaxed);
                    }
                    barrier.wait();
                    release.wait();
                    drop(reservation);
                })
            })
            .collect();
        barrier.wait();
        assert_eq!(budget.reserved_bytes(), LIMIT_BYTES);
        assert_eq!(admitted.load(Ordering::Relaxed), 10);
        release.wait();
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(budget.reserved_bytes(), 0);
    }

    #[test]
    fn shared_resource_budget_reports_arithmetic_overflow_without_wrapping() {
        let budget = ObjectMarkerOutOfCoreResourceBudget::new(u64::MAX);
        let reservation = budget.reserve(u64::MAX).unwrap();
        assert!(matches!(
            budget.reserve(1),
            Err(ObjectMarkerOutOfCoreSessionError::ArithmeticOverflow)
        ));
        assert_eq!(budget.reserved_bytes(), u64::MAX);
        drop(reservation);
        assert_eq!(budget.reserved_bytes(), 0);
    }
}
