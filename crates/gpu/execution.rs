//! Backend capabilities, frame submission, completion and runtime reports.

use std::{error::Error, fmt};

#[cfg(doc)]
use crate::TileDispatch;
use crate::{
    FrameDesc, FusionReport, PixelFormat, ProviderKind, RenderPlan, ResourceDimension,
    TensorConversionExecution, TileExecutionPlan, TilePlanError,
};

/// Static capabilities advertised by a concrete execution backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackendCapabilities {
    /// Resource dimensions that the backend can execute.
    pub dimensions: &'static [ResourceDimension],
    /// Pixel formats that the backend can execute.
    pub formats: &'static [PixelFormat],
    /// Maximum number of sampled resources in addition to the primary input.
    pub max_additional_sampled_resources: usize,
    /// Whether the backend accepts explicitly registered native shader sources.
    pub supports_native_shaders: bool,
}

impl BackendCapabilities {
    /// Returns whether a resource dimension is supported.
    pub fn supports_dimension(self, dimension: ResourceDimension) -> bool {
        self.dimensions.contains(&dimension)
    }

    /// Returns whether a pixel format is supported.
    pub fn supports_format(self, format: PixelFormat) -> bool {
        self.formats.contains(&format)
    }
}

/// Why a runtime metric is not available in an execution report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReportUnavailable {
    /// No runtime execution has produced the metric yet.
    NotExecuted,
    /// The selected executor cannot report this metric.
    Unsupported,
}

/// A runtime metric that distinguishes an observed zero from an unavailable measurement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReportValue<T> {
    /// The executor observed this value.
    Available(T),
    /// The executor did not produce this measurement.
    Unavailable(ReportUnavailable),
}

/// Why a backend cannot prove an allocation capability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocationCapabilityUnavailable {
    /// The backend does not expose or guarantee this operation.
    Unsupported,
    /// No execution has taken place yet.
    NotExecuted,
    /// The backend has no explicit proof required for this capability.
    NoProof,
}

/// Availability of one allocation or aliasing capability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocationCapability {
    /// The backend explicitly supports and can report this capability.
    Available,
    /// The capability is not available or has not been proven.
    Unavailable(AllocationCapabilityUnavailable),
}

/// Capabilities that separate logical reuse, handle reuse, and driver-memory aliasing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocationCapabilities {
    /// Whether backend-owned resource handles can be reused across compatible non-overlapping
    /// transient uses or after completion.
    pub resource_handle_reuse: AllocationCapability,
    /// Whether driver-level memory aliasing is explicitly proven by the backend.
    pub physical_memory_aliasing: AllocationCapability,
}

impl AllocationCapabilities {
    /// Returns a conservative capability set for a backend without reuse guarantees.
    pub const fn unavailable() -> Self {
        Self {
            resource_handle_reuse: AllocationCapability::Unavailable(
                AllocationCapabilityUnavailable::Unsupported,
            ),
            physical_memory_aliasing: AllocationCapability::Unavailable(
                AllocationCapabilityUnavailable::Unsupported,
            ),
        }
    }

    /// Returns the capability set for a backend with safe handle pools but no memory proof.
    pub const fn resource_handles_only() -> Self {
        Self {
            resource_handle_reuse: AllocationCapability::Available,
            physical_memory_aliasing: AllocationCapability::Unavailable(
                AllocationCapabilityUnavailable::Unsupported,
            ),
        }
    }
}

/// Allocation facts shared by GPU-only and segmented execution reports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllocationReport {
    /// Number of logical transient slots reused by the executor.
    pub logical_slot_reuse: ReportValue<usize>,
    /// Number of backend resource handles reused within this execution or from a completed pool.
    pub physical_resource_reuse: ReportValue<usize>,
    /// Number of driver-level memory allocations physically aliased.
    pub physical_memory_reuse: ReportValue<usize>,
    /// Capability evidence used to interpret the reuse counters.
    pub capabilities: AllocationCapabilities,
}

impl AllocationReport {
    /// Creates a report for an executor that has not run a plan.
    pub const fn unavailable() -> Self {
        Self::unavailable_with(AllocationCapabilities::unavailable())
    }

    /// Creates an unavailable report while retaining backend capability evidence.
    pub const fn unavailable_with(capabilities: AllocationCapabilities) -> Self {
        Self {
            logical_slot_reuse: ReportValue::Unavailable(ReportUnavailable::NotExecuted),
            physical_resource_reuse: ReportValue::Unavailable(ReportUnavailable::NotExecuted),
            physical_memory_reuse: ReportValue::Unavailable(ReportUnavailable::NotExecuted),
            capabilities,
        }
    }

    /// Creates an observed report with explicit capability semantics.
    pub const fn observed(
        logical_slot_reuse: usize,
        physical_resource_reuse: usize,
        physical_memory_reuse: ReportValue<usize>,
        capabilities: AllocationCapabilities,
    ) -> Self {
        Self {
            logical_slot_reuse: ReportValue::Available(logical_slot_reuse),
            physical_resource_reuse: ReportValue::Available(physical_resource_reuse),
            physical_memory_reuse,
            capabilities,
        }
    }
}

/// Fusion facts shared by GPU-only and segmented execution reports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusionExecutionReport {
    /// Number of fused dispatches actually executed.
    pub fused_dispatches: ReportValue<usize>,
}

/// Tile facts shared by GPU-only and segmented execution reports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileExecutionReport {
    /// Number of tile dispatches actually executed.
    pub dispatched_tiles: ReportValue<usize>,
}

/// External-provider facts shared by GPU-only and segmented execution reports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProviderExecutionReport {
    /// Provider selected for an external operation, when one was executed.
    pub provider: ReportValue<ProviderKind>,
    /// Number of external provider invocations completed.
    pub invocations: ReportValue<usize>,
}

/// Typed report contract for one graph execution.
///
/// This is a data contract only. It does not imply that a backend has executed the plan; the
/// unavailable constructor intentionally keeps that distinction visible to callers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionReport {
    /// Number of submitted GPU command batches.
    pub submissions: ReportValue<usize>,
    /// Host bytes copied into the graph.
    pub host_input_bytes: ReportValue<u64>,
    /// Host bytes copied out of the graph.
    pub host_output_bytes: ReportValue<u64>,
    /// Number of GPU-side copies recorded by the executor.
    pub gpu_copy_count: ReportValue<usize>,
    /// Number of host-side copies recorded by the executor.
    pub host_copy_count: ReportValue<usize>,
    /// Allocation reuse and aliasing facts.
    pub allocations: AllocationReport,
    /// Executed fusion facts.
    pub fusion: FusionExecutionReport,
    /// Executed tile facts.
    pub tiling: TileExecutionReport,
    /// Executed provider facts.
    pub provider: ProviderExecutionReport,
}

impl ExecutionReport {
    /// Creates a report for a plan that has not been executed by a runtime.
    pub fn unavailable() -> Self {
        let unavailable_usize = ReportValue::Unavailable(ReportUnavailable::NotExecuted);
        let unavailable_u64 = ReportValue::Unavailable(ReportUnavailable::NotExecuted);
        Self {
            submissions: unavailable_usize.clone(),
            host_input_bytes: unavailable_u64.clone(),
            host_output_bytes: unavailable_u64,
            gpu_copy_count: unavailable_usize.clone(),
            host_copy_count: unavailable_usize.clone(),
            allocations: AllocationReport {
                logical_slot_reuse: unavailable_usize.clone(),
                physical_resource_reuse: unavailable_usize.clone(),
                physical_memory_reuse: unavailable_usize.clone(),
                capabilities: AllocationCapabilities::unavailable(),
            },
            fusion: FusionExecutionReport {
                fused_dispatches: unavailable_usize.clone(),
            },
            tiling: TileExecutionReport {
                dispatched_tiles: unavailable_usize,
            },
            provider: ProviderExecutionReport {
                provider: ReportValue::Unavailable(ReportUnavailable::NotExecuted),
                invocations: ReportValue::Unavailable(ReportUnavailable::NotExecuted),
            },
        }
    }
}

/// Failure returned by [`Executor::execute_tiles`].
#[derive(Debug)]
pub enum TileExecutionError<E> {
    /// The explicit tile ABI was invalid before backend execution began.
    InvalidPlan(TilePlanError),
    /// The selected backend rejected or failed tile execution.
    Backend(E),
}

impl<E: fmt::Display> fmt::Display for TileExecutionError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPlan(error) => write!(formatter, "invalid tile execution plan: {error}"),
            Self::Backend(error) => write!(formatter, "tile backend execution failed: {error}"),
        }
    }
}

impl<E: Error + 'static> Error for TileExecutionError<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::InvalidPlan(error) => Some(error),
            Self::Backend(error) => Some(error),
        }
    }
}

/// A backend that can execute a validated neutral plan.
pub trait Backend {
    /// Backend-specific error type.
    type Error: Error + Send + Sync + 'static;
    /// Backend-specific command encoder.
    type Encoder;
    /// Backend-specific completion token.
    type Submission;

    /// Returns the backend capabilities that are stable for its lifetime.
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            dimensions: &[],
            formats: &[],
            max_additional_sampled_resources: 0,
            supports_native_shaders: false,
        }
    }

    /// Returns explicit allocation and aliasing capabilities for this backend.
    fn allocation_capabilities(&self) -> AllocationCapabilities {
        AllocationCapabilities::unavailable()
    }

    /// Returns allocation evidence from the most recent execution.
    fn allocation_report(&self) -> AllocationReport {
        AllocationReport::unavailable_with(self.allocation_capabilities())
    }

    /// Begins encoding work for one semantic frame.
    fn begin_frame(&mut self, frame: &FrameDesc) -> Result<Self::Encoder, Self::Error>;

    /// Encodes a complete plan into the supplied encoder.
    fn execute_plan(
        &mut self,
        plan: &RenderPlan,
        encoder: &mut Self::Encoder,
    ) -> Result<(), Self::Error>;

    /// Executes one validated image/tensor conversion in the current frame.
    ///
    /// The operation is passed as an explicit typed ABI. A backend that requires a host boundary
    /// must either encode that boundary through its own session API or return a precise typed
    /// unsupported error; it must never silently discard the step.
    fn execute_tensor_conversion(
        &mut self,
        conversion: &TensorConversionExecution,
        encoder: &mut Self::Encoder,
    ) -> Result<(), Self::Error>;

    /// Encodes the explicit tile dispatches in a validated tile execution plan.
    ///
    /// Implementations must consume [`TileDispatch`] windows rather than replaying the full
    /// frame pass for every tile. A backend without an executable tile ABI returns a typed
    /// unsupported error from this method.
    fn execute_tile_plan(
        &mut self,
        plan: &RenderPlan,
        tile_plan: &TileExecutionPlan,
        encoder: &mut Self::Encoder,
    ) -> Result<(), Self::Error>;

    /// Submits all commands recorded in the encoder.
    fn submit(&mut self, encoder: Self::Encoder) -> Result<Self::Submission, Self::Error>;

    /// Discards an encoder after plan encoding failed and releases its frame resources.
    fn abort(&mut self, _encoder: Self::Encoder) {}

    /// Polls whether a submitted frame has completed without blocking.
    fn poll_submission(
        &mut self,
        submission: &mut Self::Submission,
    ) -> Result<SubmissionStatus, Self::Error>;
}

impl<B> Backend for &mut B
where
    B: Backend + ?Sized,
{
    type Error = B::Error;
    type Encoder = B::Encoder;
    type Submission = B::Submission;

    fn capabilities(&self) -> BackendCapabilities {
        (**self).capabilities()
    }

    fn allocation_capabilities(&self) -> AllocationCapabilities {
        (**self).allocation_capabilities()
    }

    fn allocation_report(&self) -> AllocationReport {
        (**self).allocation_report()
    }

    fn begin_frame(&mut self, frame: &FrameDesc) -> Result<Self::Encoder, Self::Error> {
        (**self).begin_frame(frame)
    }

    fn execute_plan(
        &mut self,
        plan: &RenderPlan,
        encoder: &mut Self::Encoder,
    ) -> Result<(), Self::Error> {
        (**self).execute_plan(plan, encoder)
    }

    fn execute_tensor_conversion(
        &mut self,
        conversion: &TensorConversionExecution,
        encoder: &mut Self::Encoder,
    ) -> Result<(), Self::Error> {
        (**self).execute_tensor_conversion(conversion, encoder)
    }

    fn execute_tile_plan(
        &mut self,
        plan: &RenderPlan,
        tile_plan: &TileExecutionPlan,
        encoder: &mut Self::Encoder,
    ) -> Result<(), Self::Error> {
        (**self).execute_tile_plan(plan, tile_plan, encoder)
    }

    fn submit(&mut self, encoder: Self::Encoder) -> Result<Self::Submission, Self::Error> {
        (**self).submit(encoder)
    }

    fn abort(&mut self, encoder: Self::Encoder) {
        (**self).abort(encoder)
    }

    fn poll_submission(
        &mut self,
        submission: &mut Self::Submission,
    ) -> Result<SubmissionStatus, Self::Error> {
        (**self).poll_submission(submission)
    }
}

/// Completion state returned by a non-blocking backend poll.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmissionStatus {
    /// The submitted work is still in flight.
    Pending,
    /// The submitted work has completed and its resources may be retired.
    Ready,
}

/// Executes complete plans with one concrete, statically selected backend.
pub struct Executor<B> {
    backend: B,
}

impl<B> Executor<B> {
    /// Creates an executor around a backend instance.
    pub const fn new(backend: B) -> Self {
        Self { backend }
    }

    /// Borrows the backend for configuration or diagnostics.
    pub const fn backend(&self) -> &B {
        &self.backend
    }

    /// Mutably borrows the backend for configuration or diagnostics.
    pub const fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }
}

impl<B: Backend> Executor<B> {
    /// Returns allocation capabilities advertised by the concrete backend.
    pub fn allocation_capabilities(&self) -> AllocationCapabilities {
        self.backend.allocation_capabilities()
    }

    /// Returns allocation evidence from the most recent backend execution.
    pub fn allocation_report(&self) -> AllocationReport {
        self.backend.allocation_report()
    }

    /// Encodes and submits a complete plan as one backend submission.
    pub fn execute(
        &mut self,
        frame: &FrameDesc,
        plan: &RenderPlan,
    ) -> Result<B::Submission, B::Error> {
        let mut encoder = self.backend.begin_frame(frame)?;
        if let Err(error) = self.backend.execute_plan(plan, &mut encoder) {
            self.backend.abort(encoder);
            return Err(error);
        }
        self.backend.submit(encoder)
    }

    /// Fuses supported typed pointwise pairs and executes the resulting plan.
    ///
    /// The plan is cloned so callers can retain a canonical unfused plan for diagnostics or
    /// caching. Backends that maintain their own plan cache can pre-fuse once and call
    /// [`Self::execute`] for the hot loop.
    pub fn execute_optimized(
        &mut self,
        frame: &FrameDesc,
        plan: &RenderPlan,
    ) -> Result<(B::Submission, FusionReport), B::Error> {
        let mut optimized = plan.clone();
        let report = optimized.fuse_pointwise();
        self.execute(frame, &optimized)
            .map(|submission| (submission, report))
    }

    /// Validates and executes an explicit tile schedule as one backend submission.
    pub fn execute_tiles(
        &mut self,
        frame: &FrameDesc,
        plan: &RenderPlan,
        tile_plan: &TileExecutionPlan,
    ) -> Result<(B::Submission, ExecutionReport), TileExecutionError<B::Error>> {
        tile_plan
            .validate(plan)
            .map_err(TileExecutionError::InvalidPlan)?;
        let mut encoder = self
            .backend
            .begin_frame(frame)
            .map_err(TileExecutionError::Backend)?;
        if let Err(error) = self
            .backend
            .execute_tile_plan(plan, tile_plan, &mut encoder)
        {
            self.backend.abort(encoder);
            return Err(TileExecutionError::Backend(error));
        }
        let submission = self
            .backend
            .submit(encoder)
            .map_err(TileExecutionError::Backend)?;
        let mut report = ExecutionReport::unavailable();
        report.submissions = ReportValue::Available(1);
        report.tiling = TileExecutionReport {
            dispatched_tiles: ReportValue::Available(tile_plan.dispatches().len()),
        };
        report.allocations = self.backend.allocation_report();
        Ok((submission, report))
    }

    /// Polls a submission without blocking the caller.
    pub fn poll_submission(
        &mut self,
        submission: &mut B::Submission,
    ) -> Result<SubmissionStatus, B::Error> {
        self.backend.poll_submission(submission)
    }
}
