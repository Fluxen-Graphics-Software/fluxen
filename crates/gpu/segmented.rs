//! Segment a plan at external operations and coordinate GPU submissions and host tensors.

use std::{error::Error, fmt};

#[cfg(doc)]
use crate::Executor;
use crate::{
    Backend, ExternalInferencePass, FrameDesc, HostTensorPayload, Pass, PlanStep, RenderPlan,
    SubmissionStatus, TensorConversionExecution, TensorConversionExecutionError,
    TensorConversionKind, TensorId,
};

/// One contiguous part of a validated render plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutionSegment {
    /// Ordinary backend work represented by the half-open canonical step range.
    Gpu {
        /// First [`PlanStep`] included in the segment.
        start: usize,
        /// One past the last [`PlanStep`] included in the segment.
        end: usize,
        /// Label of the first step, used for diagnostics.
        label: String,
    },
    /// A scheduling barrier handled by an external executor.
    External(ExternalInferencePass),
}

impl ExecutionSegment {
    /// Returns whether this segment is ordinary backend work.
    pub const fn is_gpu(&self) -> bool {
        matches!(self, Self::Gpu { .. })
    }

    /// Returns whether this segment is an external operation.
    pub const fn is_external(&self) -> bool {
        matches!(self, Self::External(_))
    }

    /// Returns the diagnostic label of the segment.
    pub fn label(&self) -> &str {
        match self {
            Self::Gpu { label, .. } => label,
            Self::External(pass) => &pass.label,
        }
    }
}

impl RenderPlan {
    /// Splits the plan at external inference barriers without submitting or mapping anything.
    pub fn segments(&self) -> Vec<ExecutionSegment> {
        let mut segments = Vec::new();
        let mut gpu_start = None;

        for (index, step) in self.steps().enumerate() {
            if let PlanStep::Pass {
                pass: Pass::ExternalInference(external),
                ..
            } = step
            {
                if let Some(start) = gpu_start.take() {
                    segments.push(ExecutionSegment::Gpu {
                        start,
                        end: index,
                        label: self.step_label(start),
                    });
                }
                segments.push(ExecutionSegment::External(external.clone()));
            } else if gpu_start.is_none() {
                gpu_start = Some(index);
            }
        }

        if let Some(start) = gpu_start {
            segments.push(ExecutionSegment::Gpu {
                start,
                end: self.steps.len(),
                label: self.step_label(start),
            });
        }
        segments
    }

    fn step_label(&self, index: usize) -> String {
        match self.steps[index].resolve(self) {
            PlanStep::Pass {
                pass: Pass::Upload { texture, .. },
                ..
            } => format!("upload.texture.{}", texture.index()),
            PlanStep::Pass {
                pass: Pass::BufferUpload { buffer, .. },
                ..
            } => format!("upload.buffer.{}", buffer.index()),
            PlanStep::Pass {
                pass:
                    Pass::CopyTexture {
                        source,
                        destination,
                    },
                ..
            } => format!("copy.texture.{}.{}", source.index(), destination.index()),
            PlanStep::Pass {
                pass: Pass::Compute(pass),
                ..
            } => pass.label.clone(),
            PlanStep::Pass {
                pass: Pass::MixedCompute(pass),
                ..
            } => pass.label.clone(),
            PlanStep::Pass {
                pass: Pass::BufferCompute(pass),
                ..
            } => pass.label.clone(),
            PlanStep::Pass {
                pass: Pass::IndirectBufferCompute(pass),
                ..
            } => pass.label.clone(),
            PlanStep::Pass {
                pass: Pass::ExternalInference(pass),
                ..
            } => pass.label.clone(),
            PlanStep::TensorConversion { conversion, .. } => conversion.label.clone(),
        }
    }
}

/// Tensor resources kept alive while an external operation owns a staged invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalResourceLease {
    tensors: Vec<TensorId>,
    active: bool,
}

impl ExternalResourceLease {
    fn for_pass(pass: &ExternalInferencePass) -> Self {
        let mut tensors = pass
            .inputs
            .iter()
            .chain(pass.outputs.iter())
            .map(|binding| binding.tensor)
            .collect::<Vec<_>>();
        tensors.sort_unstable_by_key(|tensor| tensor.index());
        tensors.dedup();
        Self {
            tensors,
            active: true,
        }
    }

    /// Returns the tensor resources retained by this lease.
    pub fn tensors(&self) -> &[TensorId] {
        &self.tensors
    }

    /// Returns whether the external invocation may still access the staged resources.
    pub const fn is_active(&self) -> bool {
        self.active
    }

    fn release(&mut self) {
        self.active = false;
    }
}

/// A statically selected executor for one external graph operation.
pub trait ExternalPassExecutor {
    /// Typed error returned by the external runtime adapter.
    type Error: Error + Send + Sync + 'static;

    /// Executes one external pass while the supplied resource lease remains active.
    fn execute(
        &mut self,
        pass: &ExternalInferencePass,
        lease: &ExternalResourceLease,
    ) -> Result<(), Self::Error>;

    /// Executes a host-staged operation with typed input payloads and returns output payloads.
    ///
    /// The default keeps existing trace and custom executors source-compatible: executors that
    /// do not consume host bytes may continue implementing [`Self::execute`]. Runtime adapters
    /// override this method when they perform real inference.
    fn execute_host_staged(
        &mut self,
        pass: &ExternalInferencePass,
        lease: &ExternalResourceLease,
        _inputs: &[HostTensorPayload],
    ) -> Result<Vec<HostTensorPayload>, Self::Error> {
        self.execute(pass, lease).map(|()| Vec::new())
    }
}

impl<E> ExternalPassExecutor for &mut E
where
    E: ExternalPassExecutor + ?Sized,
{
    type Error = E::Error;

    fn execute(
        &mut self,
        pass: &ExternalInferencePass,
        lease: &ExternalResourceLease,
    ) -> Result<(), Self::Error> {
        (**self).execute(pass, lease)
    }

    fn execute_host_staged(
        &mut self,
        pass: &ExternalInferencePass,
        lease: &ExternalResourceLease,
        inputs: &[HostTensorPayload],
    ) -> Result<Vec<HostTensorPayload>, Self::Error> {
        (**self).execute_host_staged(pass, lease, inputs)
    }
}

/// Owns the backend-specific readback and upload operations at a host-staged tensor boundary.
///
/// The executor calls [`Self::prepare_read_tensor`] on the current encoder before submission
/// and [`Self::poll_read_tensor`] after that submission completes. [`Self::write_tensor`]
/// receives the next segment's encoder. The executor owns all submissions.
pub trait HostTensorBridge<B: Backend> {
    /// Typed error returned by the bridge.
    type Error: Error + Send + Sync + 'static;

    /// Appends an image-to-tensor readback copy to the current GPU encoder.
    ///
    /// The default is a compatibility hook for bridges whose readback source is already owned
    /// by the host. A backend-backed bridge overrides it to retain an asynchronous ticket until
    /// the encoder submission has completed.
    fn prepare_read_tensor(
        &mut self,
        _backend: &mut B,
        _conversion: &TensorConversionExecution,
        _encoder: &mut B::Encoder,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Reads an image-backed tensor into validated host-owned bytes.
    fn read_tensor(
        &mut self,
        backend: &mut B,
        conversion: &TensorConversionExecution,
    ) -> Result<HostTensorPayload, Self::Error>;

    /// Polls a prepared asynchronous readback without blocking the caller.
    ///
    /// The default delegates to [`Self::read_tensor`] for bridges that do not need a separate
    /// ticket. GPU bridges return `Ok(None)` until their map callback has completed.
    fn poll_read_tensor(
        &mut self,
        backend: &mut B,
        conversion: &TensorConversionExecution,
    ) -> Result<Option<HostTensorPayload>, Self::Error> {
        self.read_tensor(backend, conversion).map(Some)
    }

    /// Encodes or queues the host tensor upload for the next GPU segment.
    fn write_tensor(
        &mut self,
        backend: &mut B,
        conversion: &TensorConversionExecution,
        payload: &HostTensorPayload,
        encoder: &mut B::Encoder,
    ) -> Result<(), Self::Error>;
}

impl<B, H> HostTensorBridge<B> for &mut H
where
    B: Backend,
    H: HostTensorBridge<B> + ?Sized,
{
    type Error = H::Error;

    fn prepare_read_tensor(
        &mut self,
        backend: &mut B,
        conversion: &TensorConversionExecution,
        encoder: &mut B::Encoder,
    ) -> Result<(), Self::Error> {
        (**self).prepare_read_tensor(backend, conversion, encoder)
    }

    fn read_tensor(
        &mut self,
        backend: &mut B,
        conversion: &TensorConversionExecution,
    ) -> Result<HostTensorPayload, Self::Error> {
        (**self).read_tensor(backend, conversion)
    }

    fn poll_read_tensor(
        &mut self,
        backend: &mut B,
        conversion: &TensorConversionExecution,
    ) -> Result<Option<HostTensorPayload>, Self::Error> {
        (**self).poll_read_tensor(backend, conversion)
    }

    fn write_tensor(
        &mut self,
        backend: &mut B,
        conversion: &TensorConversionExecution,
        payload: &HostTensorPayload,
        encoder: &mut B::Encoder,
    ) -> Result<(), Self::Error> {
        (**self).write_tensor(backend, conversion, payload, encoder)
    }
}

/// Lifecycle state of a segmented external execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExternalExecutionState {
    /// The GPU prefix has been submitted and is being observed.
    GpuPrefixSubmitted,
    /// Readback data is available to the external executor.
    AwaitingStaging,
    /// The external executor is running.
    InferenceRunning,
    /// The GPU suffix has been submitted.
    GpuSuffixSubmitted,
    /// All segments and leases have completed.
    Completed,
    /// Execution stopped after a typed failure.
    Failed,
}

/// Observable events emitted by the segmented orchestration contract.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SegmentedEvent {
    /// A contiguous GPU segment completed submission.
    GpuSubmitted {
        /// Index of the submitted GPU segment.
        segment: usize,
    },
    /// A boundary readback became available.
    StagingReadback {
        /// Label associated with the affected operation or pass.
        label: String,
    },
    /// The external executor was invoked.
    ExternalInvoked {
        /// Label associated with the affected operation or pass.
        label: String,
    },
    /// External outputs were made available to the next GPU segment.
    StagingUpload {
        /// Label associated with the affected operation or pass.
        label: String,
    },
    /// All resources retained for an external pass were released.
    ResourcesRetired {
        /// Label associated with the affected operation or pass.
        label: String,
    },
    /// A tensor was copied from a completed GPU segment into host memory.
    TensorReadback {
        /// Identifier of the affected tensor.
        tensor: TensorId,
        /// Number of transferred tensor bytes.
        bytes: usize,
    },
    /// A host tensor was made available to a following GPU segment.
    TensorUpload {
        /// Identifier of the affected tensor.
        tensor: TensorId,
        /// Number of transferred tensor bytes.
        bytes: usize,
    },
}

/// Report returned by a completed or failed segmented execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentedExecutionReport {
    events: Vec<SegmentedEvent>,
    state: ExternalExecutionState,
    gpu_submissions: usize,
    external_invocations: usize,
    retired_leases: usize,
    used_single_submit_fast_path: bool,
    host_readback_bytes: usize,
    host_upload_bytes: usize,
    host_copy_count: usize,
}

impl SegmentedExecutionReport {
    /// Returns the ordered orchestration events.
    pub fn events(&self) -> &[SegmentedEvent] {
        &self.events
    }

    /// Returns the final lifecycle state.
    pub const fn state(&self) -> ExternalExecutionState {
        self.state
    }

    /// Returns the number of submitted GPU segments.
    pub const fn gpu_submissions(&self) -> usize {
        self.gpu_submissions
    }

    /// Returns the number of external invocations.
    pub const fn external_invocations(&self) -> usize {
        self.external_invocations
    }

    /// Returns the number of external resource leases retired after completion.
    pub const fn retired_leases(&self) -> usize {
        self.retired_leases
    }

    /// Returns whether a plan without external passes used the existing one-submit path.
    pub const fn used_single_submit_fast_path(&self) -> bool {
        self.used_single_submit_fast_path
    }

    /// Returns the number of bytes copied from GPU staging into host memory.
    pub const fn host_readback_bytes(&self) -> usize {
        self.host_readback_bytes
    }

    /// Returns the number of bytes copied from host memory into GPU staging/resources.
    pub const fn host_upload_bytes(&self) -> usize {
        self.host_upload_bytes
    }

    /// Returns the number of explicit host-staging copy operations.
    pub const fn host_copy_count(&self) -> usize {
        self.host_copy_count
    }

    /// Returns the number of provider invocations represented by this execution.
    pub const fn provider_invocations(&self) -> usize {
        self.external_invocations
    }
}

/// Successful segmented execution report.
pub type SegmentedExecution = SegmentedExecutionReport;

/// Result returned by a segmented host-staged execution.
pub type HostStagedExecution<BackendError, ExternalError> = Result<
    (SegmentedExecution, Vec<HostTensorPayload>),
    SegmentedExecutionError<BackendError, ExternalError>,
>;

/// Result returned by a host-staged execution that owns a backend tensor bridge.
pub type HostStagedExecutionWithBridge<BackendError, ExternalError, BridgeError> = Result<
    (SegmentedExecution, Vec<HostTensorPayload>),
    SegmentedExecutionError<BackendError, ExternalError, BridgeError>,
>;

/// Typed failure from either the selected backend or external executor.
#[derive(Debug)]
pub enum SegmentedExecutionError<
    BackendError,
    ExternalError,
    BridgeError = std::convert::Infallible,
> {
    /// Backend segment submission or completion failed.
    Backend {
        /// Backend error.
        source: BackendError,
        /// Events observed before the failure.
        report: SegmentedExecutionReport,
    },
    /// External inference failed after staging began.
    External {
        /// External executor error.
        source: ExternalError,
        /// Events observed before the failure.
        report: SegmentedExecutionReport,
    },
    /// Backend tensor readback or upload failed.
    Bridge {
        /// Bridge error.
        source: BridgeError,
        /// Events observed before the failure.
        report: SegmentedExecutionReport,
    },
    /// The immutable plan could not resolve a conversion execution contract.
    Plan {
        /// Typed plan validation error.
        source: TensorConversionExecutionError,
        /// Events observed before the failure.
        report: SegmentedExecutionReport,
    },
    /// A tensor-to-image conversion had no provider output payload.
    MissingHostTensor {
        /// Missing graph tensor.
        tensor: TensorId,
        /// Events observed before the failure.
        report: SegmentedExecutionReport,
    },
}

impl<BackendError: fmt::Display, ExternalError: fmt::Display, BridgeError: fmt::Display>
    fmt::Display for SegmentedExecutionError<BackendError, ExternalError, BridgeError>
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Backend { source, .. } => {
                write!(formatter, "segmented backend execution failed: {source}")
            }
            Self::External { source, .. } => {
                write!(formatter, "external execution failed: {source}")
            }
            Self::Bridge { source, .. } => {
                write!(formatter, "host tensor bridge failed: {source}")
            }
            Self::Plan { source, .. } => write!(formatter, "host-staged plan is invalid: {source}"),
            Self::MissingHostTensor { tensor, .. } => {
                write!(
                    formatter,
                    "host-staged output tensor {tensor:?} is unavailable"
                )
            }
        }
    }
}

impl<BackendError, ExternalError, BridgeError> Error
    for SegmentedExecutionError<BackendError, ExternalError, BridgeError>
where
    BackendError: Error + 'static,
    ExternalError: Error + 'static,
    BridgeError: Error + 'static,
{
}

impl<BackendError, ExternalError, BridgeError>
    SegmentedExecutionError<BackendError, ExternalError, BridgeError>
{
    /// Returns the final lifecycle state at the point of failure.
    pub const fn state(&self) -> ExternalExecutionState {
        match self {
            Self::Backend { report, .. }
            | Self::External { report, .. }
            | Self::Bridge { report, .. }
            | Self::Plan { report, .. }
            | Self::MissingHostTensor { report, .. } => report.state,
        }
    }

    /// Returns the partial execution report.
    pub const fn report(&self) -> &SegmentedExecutionReport {
        match self {
            Self::Backend { report, .. }
            | Self::External { report, .. }
            | Self::Bridge { report, .. }
            | Self::Plan { report, .. }
            | Self::MissingHostTensor { report, .. } => report,
        }
    }

    /// Returns whether the failure originated in the external executor.
    pub const fn is_external_failure(&self) -> bool {
        matches!(self, Self::External { .. })
    }

    /// Returns whether the failure originated in the backend tensor bridge.
    pub const fn is_bridge_failure(&self) -> bool {
        matches!(self, Self::Bridge { .. })
    }
}

/// Executes plans containing external barriers with one statically selected backend and runtime.
pub struct SegmentedExecutor<B, E> {
    backend: B,
    external: E,
}

impl<B, E> SegmentedExecutor<B, E> {
    /// Creates a segmented executor without dynamic dispatch.
    pub const fn new(backend: B, external: E) -> Self {
        Self { backend, external }
    }

    /// Borrows the backend.
    pub const fn backend(&self) -> &B {
        &self.backend
    }

    /// Borrows the external executor.
    pub const fn external(&self) -> &E {
        &self.external
    }

    /// Mutably borrows the backend.
    pub const fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Mutably borrows the external executor.
    pub const fn external_mut(&mut self) -> &mut E {
        &mut self.external
    }
}

type SegmentedBridgeResult<T, BackendError, ExternalError, BridgeError> =
    Result<T, SegmentedExecutionError<BackendError, ExternalError, BridgeError>>;

#[allow(clippy::result_large_err)]
impl<B, E> SegmentedExecutor<B, E>
where
    B: Backend,
    E: ExternalPassExecutor,
{
    /// Executes every segment in order and retains boundary resources until external completion.
    ///
    /// This synchronous orchestration helper polls backend submissions before crossing a
    /// boundary. It is deliberately separate from [`Executor::execute`], which remains the
    /// single-submit fast path for plans that contain no external passes.
    pub fn execute(
        &mut self,
        frame: &FrameDesc,
        plan: &RenderPlan,
    ) -> Result<SegmentedExecution, SegmentedExecutionError<B::Error, E::Error>> {
        self.execute_internal(frame, plan, None)
            .map(|(report, _)| report)
    }

    /// Executes a plan with explicitly supplied host-staged tensor payloads.
    ///
    /// The backend still owns GPU submission and synchronization. This method only adds the
    /// typed host boundary needed by a real external provider; it does not expose backend handles
    /// or claim device interop. Returned payloads are the external outputs produced for the graph.
    pub fn execute_host_staged(
        &mut self,
        frame: &FrameDesc,
        plan: &RenderPlan,
        inputs: &[HostTensorPayload],
    ) -> HostStagedExecution<B::Error, E::Error> {
        self.execute_internal(frame, plan, Some(inputs))
    }

    /// Executes a plan with backend-owned tensor readback and upload operations.
    ///
    /// Tensor conversions are treated as explicit synchronization boundaries. The executor
    /// submits the GPU prefix, asks the bridge for validated host bytes, invokes the selected
    /// external provider, encodes the provider output upload into the next GPU segment, and then
    /// submits the suffix. Plans without an external pass retain the ordinary one-submit path.
    pub fn execute_host_staged_with_bridge<H>(
        &mut self,
        frame: &FrameDesc,
        plan: &RenderPlan,
        bridge: &mut H,
    ) -> HostStagedExecutionWithBridge<B::Error, E::Error, H::Error>
    where
        H: HostTensorBridge<B>,
    {
        let mut report = SegmentedExecutionReport {
            events: Vec::new(),
            state: ExternalExecutionState::GpuPrefixSubmitted,
            gpu_submissions: 0,
            external_invocations: 0,
            retired_leases: 0,
            used_single_submit_fast_path: false,
            host_readback_bytes: 0,
            host_upload_bytes: 0,
            host_copy_count: 0,
        };
        let mut host_inputs = Vec::new();
        let mut host_outputs = Vec::new();
        let mut provider_outputs: Vec<HostTensorPayload> = Vec::new();
        let mut pending_uploads = Vec::<(TensorConversionExecution, HostTensorPayload)>::new();
        let mut range_start = 0;
        let mut gpu_segment = 0;
        let mut saw_external = false;

        let mut flush_gpu = |this: &mut Self,
                             start: usize,
                             end: usize,
                             report: &mut SegmentedExecutionReport,
                             pending: &mut Vec<(TensorConversionExecution, HostTensorPayload)>,
                             bridge: &mut H,
                             read: Option<&TensorConversionExecution>|
         -> SegmentedBridgeResult<
            Option<HostTensorPayload>,
            B::Error,
            E::Error,
            H::Error,
        > {
            if start == end && pending.is_empty() && read.is_none() {
                return Ok(None);
            }
            let mut encoder = match this.backend.begin_frame(frame) {
                Ok(encoder) => encoder,
                Err(source) => {
                    report.state = ExternalExecutionState::Failed;
                    return Err(SegmentedExecutionError::Backend {
                        source,
                        report: report.clone(),
                    });
                }
            };
            let subplan = plan.gpu_subplan_without_conversions(start, end);
            for (conversion, payload) in pending.drain(..) {
                if let Err(source) =
                    bridge.write_tensor(&mut this.backend, &conversion, &payload, &mut encoder)
                {
                    this.backend.abort(encoder);
                    report.state = ExternalExecutionState::Failed;
                    return Err(SegmentedExecutionError::Bridge {
                        source,
                        report: report.clone(),
                    });
                }
                report.host_upload_bytes += payload.bytes().len();
                report.host_copy_count += 1;
                report.events.push(SegmentedEvent::TensorUpload {
                    tensor: conversion.tensor,
                    bytes: payload.bytes().len(),
                });
            }
            if let Err(source) = this.backend.execute_plan(&subplan, &mut encoder) {
                this.backend.abort(encoder);
                report.state = ExternalExecutionState::Failed;
                return Err(SegmentedExecutionError::Backend {
                    source,
                    report: report.clone(),
                });
            }
            if let Some(conversion) = read
                && let Err(source) =
                    bridge.prepare_read_tensor(&mut this.backend, conversion, &mut encoder)
            {
                this.backend.abort(encoder);
                report.state = ExternalExecutionState::Failed;
                return Err(SegmentedExecutionError::Bridge {
                    source,
                    report: report.clone(),
                });
            }
            let mut submission = match this.backend.submit(encoder) {
                Ok(submission) => submission,
                Err(source) => {
                    report.state = ExternalExecutionState::Failed;
                    return Err(SegmentedExecutionError::Backend {
                        source,
                        report: report.clone(),
                    });
                }
            };
            loop {
                match this.backend.poll_submission(&mut submission) {
                    Ok(SubmissionStatus::Ready) => break,
                    Ok(SubmissionStatus::Pending) => std::thread::yield_now(),
                    Err(source) => {
                        report.state = ExternalExecutionState::Failed;
                        return Err(SegmentedExecutionError::Backend {
                            source,
                            report: report.clone(),
                        });
                    }
                }
            }
            report.gpu_submissions += 1;
            report.events.push(SegmentedEvent::GpuSubmitted {
                segment: gpu_segment,
            });
            gpu_segment += 1;
            let Some(conversion) = read else {
                return Ok(None);
            };
            loop {
                match bridge.poll_read_tensor(&mut this.backend, conversion) {
                    Ok(Some(payload)) => return Ok(Some(payload)),
                    Ok(None) => std::thread::yield_now(),
                    Err(source) => {
                        report.state = ExternalExecutionState::Failed;
                        return Err(SegmentedExecutionError::Bridge {
                            source,
                            report: report.clone(),
                        });
                    }
                }
            }
        };

        for (index, step) in plan.steps().enumerate() {
            match step {
                PlanStep::TensorConversion { conversion, .. } => {
                    let operation = match plan.tensor_conversion_execution(conversion) {
                        Ok(operation) => operation,
                        Err(source) => {
                            report.state = ExternalExecutionState::Failed;
                            return Err(SegmentedExecutionError::Plan { source, report });
                        }
                    };
                    match operation.kind {
                        TensorConversionKind::ImageToTensor => {
                            let payload = match flush_gpu(
                                self,
                                range_start,
                                index,
                                &mut report,
                                &mut pending_uploads,
                                bridge,
                                Some(&operation),
                            ) {
                                Ok(Some(payload)) => payload,
                                Ok(None) => unreachable!("readback bridge must return a payload"),
                                Err(error) => return Err(error),
                            };
                            report.host_readback_bytes += payload.bytes().len();
                            report.host_copy_count += 1;
                            report.events.push(SegmentedEvent::TensorReadback {
                                tensor: operation.tensor,
                                bytes: payload.bytes().len(),
                            });
                            if saw_external {
                                host_outputs.push(payload);
                            } else {
                                host_inputs.push(payload);
                            }
                            range_start = index + 1;
                        }
                        TensorConversionKind::TensorToImage => {
                            let payload = match provider_outputs
                                .iter()
                                .find(|payload| payload.tensor() == operation.tensor)
                                .cloned()
                            {
                                Some(payload) => payload,
                                None => {
                                    report.state = ExternalExecutionState::Failed;
                                    return Err(SegmentedExecutionError::MissingHostTensor {
                                        tensor: operation.tensor,
                                        report,
                                    });
                                }
                            };
                            pending_uploads.push((operation, payload));
                            range_start = index + 1;
                        }
                    }
                }
                PlanStep::Pass {
                    pass: Pass::ExternalInference(pass),
                    ..
                } => {
                    flush_gpu(
                        self,
                        range_start,
                        index,
                        &mut report,
                        &mut pending_uploads,
                        bridge,
                        None,
                    )?;
                    range_start = index + 1;
                    saw_external = true;
                    report.state = ExternalExecutionState::AwaitingStaging;
                    report.events.push(SegmentedEvent::StagingReadback {
                        label: pass.label.clone(),
                    });
                    let mut lease = ExternalResourceLease::for_pass(pass);
                    report.state = ExternalExecutionState::InferenceRunning;
                    report.external_invocations += 1;
                    report.events.push(SegmentedEvent::ExternalInvoked {
                        label: pass.label.clone(),
                    });
                    let outputs =
                        match self
                            .external
                            .execute_host_staged(pass, &lease, &host_inputs)
                        {
                            Ok(outputs) => outputs,
                            Err(source) => {
                                lease.release();
                                report.retired_leases += 1;
                                report.events.push(SegmentedEvent::ResourcesRetired {
                                    label: pass.label.clone(),
                                });
                                report.state = ExternalExecutionState::Failed;
                                return Err(SegmentedExecutionError::External { source, report });
                            }
                        };
                    provider_outputs = outputs.clone();
                    host_outputs.extend(outputs);
                    report.events.push(SegmentedEvent::StagingUpload {
                        label: pass.label.clone(),
                    });
                    host_inputs.clear();
                    lease.release();
                    report.retired_leases += 1;
                    report.events.push(SegmentedEvent::ResourcesRetired {
                        label: pass.label.clone(),
                    });
                }
                PlanStep::Pass { .. } => {}
            }
        }

        flush_gpu(
            self,
            range_start,
            plan.steps().len(),
            &mut report,
            &mut pending_uploads,
            bridge,
            None,
        )?;
        if report.gpu_submissions == 0 && report.external_invocations == 0 {
            report.used_single_submit_fast_path = true;
        }
        report.state = ExternalExecutionState::Completed;
        Ok((report, host_outputs))
    }

    fn execute_internal(
        &mut self,
        frame: &FrameDesc,
        plan: &RenderPlan,
        host_inputs: Option<&[HostTensorPayload]>,
    ) -> HostStagedExecution<B::Error, E::Error> {
        let segments = plan.segments();
        let mut report = SegmentedExecutionReport {
            events: Vec::new(),
            state: ExternalExecutionState::GpuPrefixSubmitted,
            gpu_submissions: 0,
            external_invocations: 0,
            retired_leases: 0,
            used_single_submit_fast_path: false,
            host_readback_bytes: 0,
            host_upload_bytes: 0,
            host_copy_count: 0,
        };
        let mut host_outputs = Vec::new();

        if !segments.iter().any(ExecutionSegment::is_external) {
            if let Err(source) = self.submit_gpu_segment(frame, plan, &mut report) {
                report.state = ExternalExecutionState::Failed;
                return Err(SegmentedExecutionError::Backend { source, report });
            }
            report.used_single_submit_fast_path = true;
            report.state = ExternalExecutionState::Completed;
            return Ok((report, host_outputs));
        }

        for (segment_index, segment) in segments.iter().enumerate() {
            match segment {
                ExecutionSegment::Gpu { start, end, .. } => {
                    if segment_index > 0 {
                        report.state = ExternalExecutionState::GpuSuffixSubmitted;
                    }
                    let subplan = plan.gpu_subplan(*start, *end);
                    if let Err(source) = self.submit_gpu_segment(frame, &subplan, &mut report) {
                        report.state = ExternalExecutionState::Failed;
                        return Err(SegmentedExecutionError::Backend { source, report });
                    }
                    report.events.push(SegmentedEvent::GpuSubmitted {
                        segment: segment_index,
                    });
                }
                ExecutionSegment::External(pass) => {
                    report.state = ExternalExecutionState::AwaitingStaging;
                    report.events.push(SegmentedEvent::StagingReadback {
                        label: pass.label.clone(),
                    });
                    let mut lease = ExternalResourceLease::for_pass(pass);
                    report.state = ExternalExecutionState::InferenceRunning;
                    report.external_invocations += 1;
                    report.events.push(SegmentedEvent::ExternalInvoked {
                        label: pass.label.clone(),
                    });
                    let invocation = match host_inputs {
                        Some(inputs) => self.external.execute_host_staged(pass, &lease, inputs),
                        None => self.external.execute(pass, &lease).map(|()| Vec::new()),
                    };
                    let outputs = match invocation {
                        Ok(outputs) => outputs,
                        Err(source) => {
                            lease.release();
                            report.retired_leases += 1;
                            report.events.push(SegmentedEvent::ResourcesRetired {
                                label: pass.label.clone(),
                            });
                            report.state = ExternalExecutionState::Failed;
                            return Err(SegmentedExecutionError::External { source, report });
                        }
                    };
                    host_outputs.extend(outputs);
                    report.events.push(SegmentedEvent::StagingUpload {
                        label: pass.label.clone(),
                    });
                    lease.release();
                    report.retired_leases += 1;
                    report.events.push(SegmentedEvent::ResourcesRetired {
                        label: pass.label.clone(),
                    });
                }
            }
        }
        report.state = ExternalExecutionState::Completed;
        Ok((report, host_outputs))
    }

    fn submit_gpu_segment(
        &mut self,
        frame: &FrameDesc,
        plan: &RenderPlan,
        report: &mut SegmentedExecutionReport,
    ) -> Result<(), B::Error> {
        let mut encoder = self.backend.begin_frame(frame)?;
        if let Err(source) = self.backend.execute_plan(plan, &mut encoder) {
            self.backend.abort(encoder);
            return Err(source);
        }
        let mut submission = self.backend.submit(encoder)?;
        while self.backend.poll_submission(&mut submission)? == SubmissionStatus::Pending {}
        report.gpu_submissions += 1;
        Ok(())
    }
}
