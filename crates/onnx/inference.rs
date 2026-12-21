use crate::tensor::{Tensor, TensorError, TensorLayout};
use fluxen_core::ScalarType;
use fluxen_gpu::{
    BackendApi, DeviceIdentity, ExternalAllocationId, ExternalInferencePass, ExternalMemoryKind,
    ExternalOperationIdentity, ExternalPassExecutor, ExternalProviderCapabilities,
    ExternalResourceLease, GraphNode, HostTensorPayload, HostTensorPayloadError,
    InferencePlacement as GraphInferencePlacement, IoBindingCapabilities, IoBindingPlan,
    MemoryOwner, SyncMechanism, SyncProducer, TensorId, TensorInteropCapabilities, TensorResource,
    ZeroCopyError, ZeroCopyExecutionReport, ZeroCopyPlan, ZeroCopyRequest, ZeroCopyStrictness,
};
use fluxen_gpu::{ExternalTensorBinding, GraphError, PassId, RenderGraph, TensorDescriptor};
pub use fluxen_gpu::{InferencePlacement, ProviderKind, ProviderPolicy};
#[cfg(any(feature = "cuda", feature = "coreml"))]
use ort::ep::ExecutionProvider;
use ort::{environment::Environment, session::Session, value::TensorRef as OrtTensorRef};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    env,
    path::{Path, PathBuf},
    sync::Mutex,
    time::Instant,
};
use thiserror::Error;

/// Runtime ABI identity used in render-plan cache keys for this adapter.
pub const RUNTIME_ABI: &str = "ort-2.0.0-rc.15-motionforge-adapter-v2";

/// Stable SHA-256 identity of an ONNX model artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ModelHash([u8; 32]);

impl ModelHash {
    /// Hashes model bytes without retaining the artifact.
    pub fn from_bytes(bytes: &[u8]) -> Self {
        Self(Sha256::digest(bytes).into())
    }

    /// Returns the raw SHA-256 bytes for cache keys and reproducibility records.
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

/// Owned model metadata independent of the runtime session representation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelDescriptor {
    name: String,
    model_hash: ModelHash,
}

impl ModelDescriptor {
    /// Creates a descriptor from an artifact name and model bytes.
    pub fn from_bytes(name: impl Into<String>, bytes: &[u8]) -> Self {
        Self {
            name: name.into(),
            model_hash: ModelHash::from_bytes(bytes),
        }
    }

    /// Returns the caller-provided model name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the artifact hash.
    pub const fn model_hash(&self) -> ModelHash {
        self.model_hash
    }

    /// Builds the neutral graph identity for this model and an inference node.
    pub fn operation_identity(&self, node: &InferenceNode) -> ExternalOperationIdentity {
        self.operation_identity_for_signature(node.signature_hash())
    }

    fn operation_identity_for_signature(
        &self,
        signature_hash: [u8; 32],
    ) -> ExternalOperationIdentity {
        ExternalOperationIdentity {
            model_hash: *self.model_hash.as_bytes(),
            signature_hash,
            runtime_abi: RUNTIME_ABI.into(),
        }
    }
}

/// Provider capability report without runtime-specific handles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProviderCapabilities {
    supported: Vec<ProviderKind>,
    available: Vec<ProviderKind>,
}

/// Runtime evidence supplied by a CUDA-capable ONNX Runtime adapter.
///
/// This is deliberately separate from `ProviderCapabilities`: an execution provider being
/// compiled into ONNX Runtime does not prove that it can import a particular native allocation.
/// A concrete CUDA adapter must provide this evidence only after loading the provider runtime and
/// enabling its I/O-binding path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaZeroCopyRuntime {
    runtime_abi: String,
}

/// Typed failures while discovering or validating the CUDA zero-copy proof boundary.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum CudaZeroCopyError {
    /// The ONNX Runtime CUDA provider feature was not compiled into this adapter.
    #[error("CUDA zero-copy support is disabled; enable the `cuda` feature")]
    FeatureDisabled,
    /// The CUDA-capable ONNX Runtime or its provider could not be discovered.
    #[error("CUDA zero-copy runtime is unavailable: {message}")]
    RuntimeUnavailable {
        /// Discovery failure reported by the runtime or provider.
        message: String,
    },
    /// The supplied allocation/device family is not CUDA.
    #[error("CUDA zero-copy requires the CUDA backend, got {actual:?}")]
    BackendApiMismatch {
        /// Backend API reported for the supplied device.
        actual: BackendApi,
    },
    /// The provider capability report is for a different provider.
    #[error("CUDA zero-copy requires the CUDA provider, got {actual:?}")]
    ProviderMismatch {
        /// Provider identified by the capability report.
        actual: ProviderKind,
    },
    /// The provider or backend capability report is incomplete for this proof.
    #[error("CUDA zero-copy capability is missing: {reason}")]
    CapabilityMissing {
        /// Explanation of the missing capability.
        reason: String,
    },
    /// An interop binding failed neutral allocation, lease, or descriptor validation.
    #[error("CUDA zero-copy interop validation failed: {0}")]
    Interop(#[from] ZeroCopyError),
    /// The provider must retain shared ownership of every certified allocation.
    #[error("CUDA zero-copy requires shared ownership for allocation {allocation:?}")]
    SharedOwnershipRequired {
        /// Allocation without the required shared ownership.
        allocation: ExternalAllocationId,
    },
    /// The provider did not publish a completion token for an allocation.
    #[error("CUDA provider completion is missing for allocation {allocation:?}")]
    ProviderCompletionMissing {
        /// Allocation for which the provider supplied no completion token.
        allocation: ExternalAllocationId,
    },
    /// The provider completion token does not match the certified CUDA device/event contract.
    #[error("CUDA provider synchronization does not match allocation {allocation:?}")]
    ProviderSynchronizationMismatch {
        /// Allocation associated with the incompatible completion token.
        allocation: ExternalAllocationId,
    },
    /// Any host payload copy invalidates the device-interoperability certificate.
    #[error("CUDA zero-copy proof observed a host payload copy")]
    HostCopyObserved,
}

impl CudaZeroCopyRuntime {
    /// Creates adapter-supplied runtime evidence for contract integration.
    pub fn contract(runtime_abi: impl Into<String>) -> Self {
        Self {
            runtime_abi: runtime_abi.into(),
        }
    }

    /// Discovers a CUDA execution-provider runtime without claiming allocation interop.
    ///
    /// Normal runs return `Ok(None)` when the optional provider is unavailable. Setting
    /// `MOTIONFORGE_REQUIRE_ZERO_COPY=1` turns the same absence into a typed error.
    pub fn from_environment() -> Result<Option<Self>, CudaZeroCopyError> {
        match Self::discover() {
            Ok(runtime) => Ok(Some(runtime)),
            Err(error) if !zero_copy_is_required() => {
                eprintln!("SKIP: CUDA zero-copy runtime unavailable: {error}");
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// Returns the runtime ABI evidence used in the certificate identity.
    pub fn runtime_abi(&self) -> &str {
        &self.runtime_abi
    }

    fn discover() -> Result<Self, CudaZeroCopyError> {
        #[cfg(not(feature = "cuda"))]
        {
            Err(CudaZeroCopyError::FeatureDisabled)
        }
        #[cfg(feature = "cuda")]
        {
            let path = env::var_os("MOTIONFORGE_ONNX_RUNTIME").map(PathBuf::from);
            runtime_environment(path.as_deref()).map_err(|error| {
                CudaZeroCopyError::RuntimeUnavailable {
                    message: error.to_string(),
                }
            })?;
            let available = ort::ep::CUDA::is_available().map_err(|error| {
                CudaZeroCopyError::RuntimeUnavailable {
                    message: error.to_string(),
                }
            })?;
            if !available {
                return Err(CudaZeroCopyError::RuntimeUnavailable {
                    message: "ONNX Runtime does not advertise CUDAExecutionProvider".into(),
                });
            }
            Ok(Self::contract(format!("{RUNTIME_ABI}-cuda-zero-copy-v1")))
        }
    }
}

/// Provider-specific proof that CUDA and MotionForge retain the same native allocations.
///
/// The certificate is an interop contract, not a claim that wgpu memory is CUDA memory. It can
/// only be issued for `BackendApi::Cuda`, CUDA I/O binding, shared leases, matching descriptors,
/// and completed backend/provider synchronization tokens. Host copies are structurally zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaZeroCopyCertificate {
    runtime_abi: String,
    device: DeviceIdentity,
    plan: ZeroCopyPlan,
    input_allocations: Vec<ExternalAllocationId>,
    output_allocations: Vec<ExternalAllocationId>,
    report: ZeroCopyExecutionReport,
}

impl CudaZeroCopyCertificate {
    /// Issues a certificate after validating the complete CUDA interop proof boundary.
    pub fn issue(
        runtime: CudaZeroCopyRuntime,
        capabilities: ExternalProviderCapabilities,
        device: DeviceIdentity,
        input_bindings: Vec<IoBindingPlan>,
        output_bindings: Vec<IoBindingPlan>,
    ) -> Result<Self, CudaZeroCopyError> {
        if runtime.runtime_abi.is_empty() {
            return Err(CudaZeroCopyError::RuntimeUnavailable {
                message: "CUDA runtime ABI identity is empty".into(),
            });
        }
        if device.api != BackendApi::Cuda {
            return Err(CudaZeroCopyError::BackendApiMismatch { actual: device.api });
        }
        if capabilities.provider != ProviderKind::Cuda {
            return Err(CudaZeroCopyError::ProviderMismatch {
                actual: capabilities.provider,
            });
        }
        if capabilities.device != device {
            return Err(CudaZeroCopyError::Interop(ZeroCopyError::DeviceMismatch {
                requested: Box::new(device),
                available: Box::new(capabilities.device),
            }));
        }
        if !capabilities
            .memory
            .contains(&ExternalMemoryKind::CudaBuffer)
            || !capabilities
                .synchronization
                .contains(&SyncMechanism::CudaEvent)
            || !capabilities.io_binding.inputs
            || !capabilities.io_binding.outputs
            || !capabilities.io_binding.aliases
        {
            return Err(CudaZeroCopyError::CapabilityMissing {
                reason:
                    "CUDA buffer import/export, I/O binding aliases, or CUDA events are missing"
                        .into(),
            });
        }

        if input_bindings.is_empty() || output_bindings.is_empty() {
            return Err(CudaZeroCopyError::Interop(ZeroCopyError::EmptyBindings));
        }
        let request = ZeroCopyRequest {
            provider: ProviderPolicy::RequiredWithSync {
                provider: ProviderKind::Cuda,
                sync: SyncMechanism::CudaEvent,
            },
            device,
            strictness: ZeroCopyStrictness::Required,
            input_bindings: input_bindings.clone(),
            output_bindings: output_bindings.clone(),
        };
        let plan = request.negotiate(&capabilities)?;
        let all_bindings = input_bindings
            .iter()
            .chain(&output_bindings)
            .collect::<Vec<_>>();
        for binding in &all_bindings {
            let lease = binding.lease().ok_or_else(|| {
                CudaZeroCopyError::Interop(ZeroCopyError::MissingLease {
                    name: binding.model_port().into(),
                })
            })?;
            if lease.owner() != MemoryOwner::Shared {
                return Err(CudaZeroCopyError::SharedOwnershipRequired {
                    allocation: binding.allocation(),
                });
            }
            let completion =
                lease
                    .completion()
                    .ok_or(CudaZeroCopyError::ProviderCompletionMissing {
                        allocation: binding.allocation(),
                    })?;
            if completion.producer() != SyncProducer::Provider
                || completion.device() != device
                || completion.mechanism() != SyncMechanism::CudaEvent
                || completion.generation() < lease.ready().generation()
            {
                return Err(CudaZeroCopyError::ProviderSynchronizationMismatch {
                    allocation: binding.allocation(),
                });
            }
        }
        let report = ZeroCopyExecutionReport::from_bindings(
            ProviderKind::Cuda,
            GraphInferencePlacement::DeviceInterop,
            input_bindings
                .iter()
                .chain(&output_bindings)
                .cloned()
                .collect(),
        )?;
        if report.host_copy_count() != 0 {
            return Err(CudaZeroCopyError::HostCopyObserved);
        }
        Ok(Self {
            runtime_abi: runtime.runtime_abi,
            device,
            plan,
            input_allocations: input_bindings
                .iter()
                .map(IoBindingPlan::allocation)
                .collect(),
            output_allocations: output_bindings
                .iter()
                .map(IoBindingPlan::allocation)
                .collect(),
            report,
        })
    }

    /// Returns the provider identity proven by this certificate.
    pub const fn provider(&self) -> ProviderKind {
        ProviderKind::Cuda
    }

    /// Returns the CUDA device identity proven by this certificate.
    pub const fn device(&self) -> DeviceIdentity {
        self.device
    }

    /// Returns the runtime ABI identity supplied by the provider adapter.
    pub fn runtime_abi(&self) -> &str {
        &self.runtime_abi
    }

    /// Returns the immutable negotiated device-interoperability plan.
    pub const fn plan(&self) -> &ZeroCopyPlan {
        &self.plan
    }

    /// Returns the exact input allocation identities bound to CUDA.
    pub fn input_allocations(&self) -> &[ExternalAllocationId] {
        &self.input_allocations
    }

    /// Returns the exact output allocation identities bound to CUDA.
    pub fn output_allocations(&self) -> &[ExternalAllocationId] {
        &self.output_allocations
    }

    /// Returns the zero-copy execution report. Host copies are always zero for a valid proof.
    pub const fn report(&self) -> &ZeroCopyExecutionReport {
        &self.report
    }
}

fn zero_copy_is_required() -> bool {
    matches!(
        env::var("MOTIONFORGE_REQUIRE_ZERO_COPY").ok().as_deref(),
        Some("1") | Some("true") | Some("TRUE")
    )
}

impl ProviderCapabilities {
    /// Creates a capability report.
    pub fn new(available: impl IntoIterator<Item = ProviderKind>) -> Self {
        let available = available.into_iter().collect::<Vec<_>>();
        Self {
            supported: available.clone(),
            available,
        }
    }

    /// Creates a capability report for providers understood by the adapter but not loaded.
    pub fn unavailable(supported: impl IntoIterator<Item = ProviderKind>) -> Self {
        Self {
            supported: supported.into_iter().collect(),
            available: Vec::new(),
        }
    }

    /// Returns providers implemented by this adapter build.
    pub fn supported(&self) -> &[ProviderKind] {
        &self.supported
    }

    /// Returns the advertised providers.
    pub fn available(&self) -> &[ProviderKind] {
        &self.available
    }
}

/// Host/runtime transfer measurements for one inference call.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TransferMetrics {
    /// Bytes of temporary host input storage materialized by MotionForge before ORT execution.
    ///
    /// A borrowed, aligned input slice reports zero. Unaligned input requires a native-endian
    /// conversion buffer and reports its size. Provider-internal staging is not included.
    pub input_bytes: usize,
    /// Bytes copied out of the runtime output tensor.
    pub output_bytes: usize,
    /// Time spent in layout conversion and tensor packing.
    pub conversion_nanos: u128,
}

/// Observable inference execution report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InferenceReport {
    /// Provider selected by the explicit policy.
    pub provider: ProviderKind,
    /// Placement used for this invocation.
    pub placement: InferencePlacement,
    /// Transfer and conversion measurements.
    pub transfer: TransferMetrics,
    /// Runtime execution duration.
    pub inference_nanos: u128,
    /// Whether an ordered preferred policy selected a later provider.
    pub fell_back: bool,
    /// The graph-level provider and placement decision, including fallback and copy counts.
    pub decision: ExecutionDecision,
    /// Whether a previously compiled shape/provider plan was reused.
    pub plan_reused: bool,
}

/// Provider and placement decision made at an external graph boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionDecision {
    /// The first provider requested by the graph policy, if one was specified.
    pub requested_provider: Option<ProviderKind>,
    /// The provider that actually executes the operation.
    pub actual_provider: ProviderKind,
    /// Placement requested by the graph pass.
    pub requested_placement: GraphInferencePlacement,
    /// Placement used by the adapter.
    pub actual_placement: GraphInferencePlacement,
    /// Number of input staging copies for this invocation.
    pub input_copies: usize,
    /// Number of output staging copies for this invocation.
    pub output_copies: usize,
    /// Whether the requested placement or provider was lowered to a fallback.
    pub fell_back: bool,
}

/// A validated input/output binding for a model invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorBinding {
    name: String,
    layout: TensorLayout,
}

impl TensorBinding {
    /// Creates a named tensor binding with an explicit layout.
    pub fn new(name: impl Into<String>, layout: TensorLayout) -> Result<Self, InferenceError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(InferenceError::EmptyBindingName);
        }
        Ok(Self { name, layout })
    }

    /// Returns the runtime input/output name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the expected layout.
    pub fn layout(&self) -> &TensorLayout {
        &self.layout
    }
}

/// Configuration for loading the runtime without downloading binaries.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RuntimeConfig {
    /// Optional path to the process-wide ONNX Runtime library.
    ///
    /// Explicit paths must identify a regular file and agree with any library already loaded.
    pub runtime_path: Option<PathBuf>,
    /// Provider selection policy.
    pub provider_policy: ProviderPolicy,
    /// Makes missing runtime prerequisites a hard failure in discovery helpers and tests.
    pub require_runtime: bool,
}

impl RuntimeConfig {
    /// Reads runtime path, provider policy, and strictness from process environment.
    pub fn from_env() -> Result<Self, InferenceError> {
        let provider_policy = match env::var("MOTIONFORGE_ONNX_PROVIDER") {
            Ok(value) => ProviderPolicy::required(parse_provider(&value)?),
            Err(env::VarError::NotPresent) => ProviderPolicy::Auto,
            Err(error) => {
                return Err(InferenceError::Environment {
                    variable: "MOTIONFORGE_ONNX_PROVIDER",
                    message: error.to_string(),
                });
            }
        };
        Ok(Self {
            runtime_path: env::var_os("MOTIONFORGE_ONNX_RUNTIME").map(PathBuf::from),
            provider_policy,
            require_runtime: env_truthy("MOTIONFORGE_REQUIRE_ONNX")?,
        })
    }
}

struct RuntimeState {
    library: Option<RuntimeLibrary>,
    environment: Option<Environment>,
}

struct RuntimeLibrary {
    canonical_path: Option<PathBuf>,
}

static RUNTIME_STATE: Mutex<RuntimeState> = Mutex::new(RuntimeState {
    library: None,
    environment: None,
});

fn runtime_environment(explicit_path: Option<&Path>) -> Result<Environment, InferenceError> {
    let requested = explicit_path.map(canonical_runtime_path).transpose()?;
    let mut state = RUNTIME_STATE.lock().map_err(runtime_unavailable)?;
    if let (Some(requested), Some(loaded)) = (&requested, &state.library)
        && loaded.canonical_path.as_ref() != Some(requested)
    {
        return Err(InferenceError::RuntimeLibraryConflict {
            requested: requested.clone(),
            loaded: loaded.canonical_path.clone(),
        });
    }
    if let Some(environment) = &state.environment {
        return Ok(environment.clone());
    }

    let builder = if state.library.is_some() {
        ort::init()
    } else {
        let (path, canonical_path) = match requested {
            Some(path) => (path.clone(), Some(path)),
            None => discover_runtime_library(),
        };
        let builder = catch_runtime_error(|| ort::init_from(&path).map_err(runtime_unavailable))?;
        // ORT pins its dynamic library before it builds the environment. A failed build
        // may be retried, while the original library identity must remain fixed.
        state.library = Some(RuntimeLibrary { canonical_path });
        builder
    };
    let environment = catch_runtime_error(|| builder.build().map_err(runtime_unavailable))?;
    // ORT allows only one environment build per process, even after all sessions drop.
    state.environment = Some(environment.clone());
    Ok(environment)
}

fn canonical_runtime_path(path: &Path) -> Result<PathBuf, InferenceError> {
    let path = resolve_runtime_path(path);
    let canonical = path.canonicalize().map_err(|error| {
        runtime_unavailable(format!(
            "could not resolve library {}: {error}",
            path.display()
        ))
    })?;
    if !canonical.is_file() {
        return Err(runtime_unavailable(format!(
            "library {} is not a regular file",
            canonical.display()
        )));
    }
    Ok(canonical)
}

fn discover_runtime_library() -> (PathBuf, Option<PathBuf>) {
    let path = env::var("ORT_DYLIB_PATH")
        .ok()
        .filter(|path| !path.is_empty())
        .unwrap_or_else(|| {
            format!(
                "{}onnxruntime{}",
                env::consts::DLL_PREFIX,
                env::consts::DLL_SUFFIX
            )
        });
    let path = resolve_runtime_path(Path::new(&path));
    if (path.is_absolute() || path.components().count() > 1)
        && let Ok(canonical) = path.canonicalize()
        && canonical.is_file()
    {
        return (canonical.clone(), Some(canonical));
    }
    (path, None)
}

fn resolve_runtime_path(path: &Path) -> PathBuf {
    if path.is_relative()
        && let Ok(executable) = env::current_exe()
        && let Some(directory) = executable.parent()
    {
        let candidate = directory.join(path);
        if candidate.exists() {
            return candidate;
        }
    }
    path.to_path_buf()
}

fn catch_runtime_error<T>(
    operation: impl FnOnce() -> Result<T, InferenceError>,
) -> Result<T, InferenceError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(operation))
        .map_err(|panic| runtime_unavailable(panic_message(panic)))?
}

fn runtime_unavailable(error: impl std::fmt::Display) -> InferenceError {
    InferenceError::RuntimeUnavailable {
        message: error.to_string(),
    }
}

fn env_truthy(name: &'static str) -> Result<bool, InferenceError> {
    match env::var(name) {
        Ok(value) => match value.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Ok(true),
            "0" | "false" | "no" | "off" => Ok(false),
            _ => Err(InferenceError::Environment {
                variable: name,
                message: format!("expected a boolean, received {value:?}"),
            }),
        },
        Err(env::VarError::NotPresent) => Ok(false),
        Err(error) => Err(InferenceError::Environment {
            variable: name,
            message: error.to_string(),
        }),
    }
}

fn parse_provider(value: &str) -> Result<ProviderKind, InferenceError> {
    match value.trim().to_ascii_lowercase().as_str() {
        "cpu" => Ok(ProviderKind::Cpu),
        "cuda" => Ok(ProviderKind::Cuda),
        "tensorrt" | "tensor_rt" => Ok(ProviderKind::TensorRt),
        "directml" | "direct_ml" => Ok(ProviderKind::DirectMl),
        "coreml" | "core_ml" => Ok(ProviderKind::CoreMl),
        "openvino" => Ok(ProviderKind::OpenVino),
        "webgpu" | "web_gpu" => Ok(ProviderKind::WebGpu),
        _ => Err(InferenceError::Environment {
            variable: "MOTIONFORGE_ONNX_PROVIDER",
            message: format!("unknown provider {value:?}"),
        }),
    }
}

/// A validated inference node that owns no backend or runtime handles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InferenceNode {
    input: TensorBinding,
    output: Option<TensorBinding>,
    placement: InferencePlacement,
    provider_policy: ProviderPolicy,
}

/// Graph resources and pass created by an ONNX inference node.
///
/// The returned identifiers are ordinary neutral graph identifiers. The node does not execute
/// the model or submit backend work while it is being attached to a graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InferenceGraphNode {
    /// Tensor consumed by the inference operation.
    pub input: TensorId,
    /// Tensor produced by the inference operation.
    pub output: TensorId,
    /// External inference pass recorded in the graph.
    pub pass: PassId,
}

/// A model-bound ONNX graph operation builder.
///
/// The builder owns no runtime handles and can only be created from an [`OnnxModel`]. This keeps
/// model identity attached to the operation and prevents a graph declaration from being paired
/// with a different loaded model later.
pub struct InferenceOpBuilder<'model> {
    model: &'model OnnxModel,
    input: Option<(String, TensorId)>,
    outputs: Vec<InferenceOutputSpec>,
    placement: InferencePlacement,
    provider_policy: ProviderPolicy,
}

#[derive(Clone, Debug)]
struct InferenceOutputSpec {
    name: String,
    descriptor: TensorDescriptor,
}

/// Named graph tensors produced by an attached inference operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InferenceOutputs {
    tensors: Vec<(String, TensorId)>,
}

impl InferenceOutputs {
    /// Returns the graph tensor bound to a named model output.
    pub fn tensor(&self, name: &str) -> Result<TensorId, OutputLookupError> {
        self.tensors
            .iter()
            .find(|(output, _)| output == name)
            .map(|(_, tensor)| *tensor)
            .ok_or_else(|| OutputLookupError {
                name: name.to_owned(),
            })
    }

    /// Returns all output names in declaration order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.iter().map(|(name, _)| name.as_str())
    }
}

/// A named output lookup failure.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[error("inference output {name:?} was not declared")]
pub struct OutputLookupError {
    name: String,
}

impl InferenceOpBuilder<'_> {
    /// Binds a graph tensor to a model input name.
    pub fn input(mut self, name: impl Into<String>, tensor: TensorId) -> Self {
        self.input = Some((name.into(), tensor));
        self
    }

    /// Declares one named model output and its graph tensor descriptor.
    pub fn output(mut self, name: impl Into<String>, descriptor: TensorDescriptor) -> Self {
        self.outputs.push(InferenceOutputSpec {
            name: name.into(),
            descriptor,
        });
        self
    }

    /// Selects the requested provider policy for this graph operation.
    pub fn provider(mut self, policy: ProviderPolicy) -> Self {
        self.provider_policy = policy;
        self
    }

    /// Selects the requested memory placement for this graph operation.
    pub const fn placement(mut self, placement: InferencePlacement) -> Self {
        self.placement = placement;
        self
    }

    /// Validates and atomically attaches this operation to a render graph.
    pub fn attach(self, graph: &mut RenderGraph) -> Result<InferenceOutputs, InferenceBuildError> {
        let (input_name, input_id) = self.input.ok_or(InferenceBuildError::MissingInput)?;
        if input_name.trim().is_empty() {
            return Err(InferenceBuildError::EmptyBindingName);
        }
        if self.outputs.is_empty() {
            return Err(InferenceBuildError::MissingOutputs);
        }
        let input_descriptor = graph
            .tensor_descriptor(input_id)
            .ok_or(GraphError::UnknownTensor { tensor: input_id })?
            .clone();
        input_descriptor
            .validate()
            .map_err(GraphError::InvalidTensorDescriptor)?;

        let mut names = std::collections::HashSet::new();
        for output in &self.outputs {
            if output.name.trim().is_empty() || !names.insert(output.name.as_str()) {
                return Err(InferenceBuildError::EmptyOrDuplicateOutput {
                    name: output.name.clone(),
                });
            }
            output
                .descriptor
                .validate()
                .map_err(GraphError::InvalidTensorDescriptor)?;
        }

        let signature_hash =
            inference_signature_hash(&input_name, &input_descriptor, &self.outputs);
        let identity = self
            .model
            .descriptor
            .operation_identity_for_signature(signature_hash);
        let mut output_ids = Vec::with_capacity(self.outputs.len());
        for output in &self.outputs {
            let resource = TensorResource::new(output.name.clone(), output.descriptor.clone());
            output_ids.push(graph.create_tensor(resource)?);
        }
        let pass = ExternalInferencePass {
            label: format!("onnx.{}", self.model.descriptor.name()),
            operation: "onnx.inference".into(),
            identity,
            inputs: vec![ExternalTensorBinding {
                name: input_name,
                tensor: input_id,
                descriptor: input_descriptor,
            }],
            outputs: self
                .outputs
                .iter()
                .zip(output_ids.iter().copied())
                .map(|(output, tensor)| ExternalTensorBinding {
                    name: output.name.clone(),
                    tensor,
                    descriptor: output.descriptor.clone(),
                })
                .collect(),
            provider: map_provider_policy(&self.provider_policy),
            placement: map_placement(self.placement),
        };
        graph.add_external_inference_pass(pass)?;
        Ok(InferenceOutputs {
            tensors: self
                .outputs
                .into_iter()
                .zip(output_ids)
                .map(|(output, tensor)| (output.name, tensor))
                .collect(),
        })
    }
}

impl GraphNode for InferenceOpBuilder<'_> {
    type Output = InferenceOutputs;
    type Error = InferenceBuildError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        InferenceOpBuilder::attach(self, graph)
    }
}

/// Cache identity for a compiled inference execution plan.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct InferencePlanKey {
    /// Model artifact identity.
    pub model_hash: ModelHash,
    /// Node input/output signature identity.
    pub signature_hash: [u8; 32],
    /// Concrete input shape specialization.
    pub input_shape: Vec<usize>,
    /// Concrete output shape specialization when known.
    pub output_shape: Vec<usize>,
    /// Selected provider.
    pub provider: ProviderKind,
    /// Selected memory placement.
    pub placement: InferencePlacement,
    /// Runtime and adapter ABI identity.
    pub runtime_abi: &'static str,
}

/// Immutable plan selected before the frame hot path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledInferencePlan {
    key: InferencePlanKey,
    input_bytes: usize,
    output_bytes: Option<usize>,
}

impl CompiledInferencePlan {
    /// Returns the complete cache identity.
    pub const fn key(&self) -> &InferencePlanKey {
        &self.key
    }

    /// Returns the packed input size expected by the plan.
    pub const fn input_bytes(&self) -> usize {
        self.input_bytes
    }

    /// Returns the packed output size when the model output shape is known.
    pub const fn output_bytes(&self) -> Option<usize> {
        self.output_bytes
    }

    /// Returns the provider selected by compilation.
    pub const fn provider(&self) -> ProviderKind {
        self.key.provider
    }

    /// Returns the placement selected by compilation.
    pub const fn placement(&self) -> InferencePlacement {
        self.key.placement
    }
}

/// Reusable cache for shape-specialized inference plans.
#[derive(Clone, Debug, Default)]
pub struct InferencePlanCache {
    plans: HashMap<InferencePlanKey, CompiledInferencePlan>,
}

impl InferencePlanCache {
    /// Creates an empty plan cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of compiled shape/provider variants.
    pub fn len(&self) -> usize {
        self.plans.len()
    }

    /// Returns whether no plans have been compiled.
    pub fn is_empty(&self) -> bool {
        self.plans.is_empty()
    }

    /// Compiles or reuses a plan for a concrete input/output shape pair.
    pub fn get_or_compile(
        &mut self,
        model: &OnnxModel,
        node: &InferenceNode,
        input_shape: &[usize],
        output_shape: Option<&[usize]>,
    ) -> Result<&CompiledInferencePlan, InferenceError> {
        let plan = node.compile_plan(model, input_shape, output_shape)?;
        let key = plan.key.clone();
        Ok(self.plans.entry(key).or_insert(plan))
    }
}

impl InferenceNode {
    /// Creates a host-staged inference node.
    pub fn new(input: TensorBinding) -> Self {
        Self {
            input,
            output: None,
            placement: InferencePlacement::HostStaging,
            provider_policy: ProviderPolicy::Auto,
        }
    }

    /// Selects an output by name and layout.
    pub fn with_output(mut self, output: TensorBinding) -> Self {
        self.output = Some(output);
        self
    }

    /// Selects the execution placement.
    pub const fn with_placement(mut self, placement: InferencePlacement) -> Self {
        self.placement = placement;
        self
    }

    /// Selects the provider policy.
    pub fn with_provider_policy(mut self, policy: ProviderPolicy) -> Self {
        self.provider_policy = policy;
        self
    }

    /// Adds this declarative inference node to a neutral render graph.
    ///
    /// The input and output descriptors are validated by the graph. A descriptor marked as
    /// external is imported; the other descriptor is created as a transient graph resource.
    /// Runtime loading and execution happen later through an external executor.
    pub fn add_to_graph(
        &self,
        graph: &mut RenderGraph,
        model: &ModelDescriptor,
        input: TensorResource,
        output: TensorResource,
    ) -> Result<InferenceGraphNode, GraphError> {
        let input_id = if input.external {
            graph.import_tensor(input)?
        } else {
            graph.create_tensor(input)?
        };
        let output_id = if output.external {
            graph.import_tensor(output)?
        } else {
            graph.create_tensor(output)?
        };
        let input_descriptor = graph
            .tensor_descriptor(input_id)
            .expect("graph inserted the input tensor")
            .clone();
        let output_descriptor = graph
            .tensor_descriptor(output_id)
            .expect("graph inserted the output tensor")
            .clone();
        let output_binding = self.output.as_ref().map_or_else(
            || TensorBinding::new("output", self.input.layout.clone()).expect("static binding"),
            Clone::clone,
        );
        if !same_layout(input_descriptor.layout.clone(), self.input.layout.clone()) {
            return Err(GraphError::ExternalTensorDescriptorMismatch {
                label: model.name().to_owned(),
                tensor: input_id,
            });
        }
        if !same_layout(
            output_descriptor.layout.clone(),
            output_binding.layout.clone(),
        ) {
            return Err(GraphError::ExternalTensorDescriptorMismatch {
                label: model.name().to_owned(),
                tensor: output_id,
            });
        }
        let pass = ExternalInferencePass {
            label: format!("onnx.{}", model.name()),
            operation: "onnx.inference".into(),
            identity: model.operation_identity(self),
            inputs: vec![ExternalTensorBinding {
                name: self.input.name.clone(),
                tensor: input_id,
                descriptor: input_descriptor,
            }],
            outputs: vec![ExternalTensorBinding {
                name: output_binding.name.clone(),
                tensor: output_id,
                descriptor: output_descriptor,
            }],
            provider: map_provider_policy(&self.provider_policy),
            placement: map_placement(self.placement),
        };
        let pass_id = graph.add_external_inference_pass(pass)?;
        Ok(InferenceGraphNode {
            input: input_id,
            output: output_id,
            pass: pass_id,
        })
    }

    /// Returns the input binding.
    pub const fn input(&self) -> &TensorBinding {
        &self.input
    }

    /// Returns capabilities for the configured CPU/staging adapter build.
    pub fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::unavailable([ProviderKind::Cpu])
    }

    /// Compiles the provider, placement, and concrete shape specialization for one model.
    pub fn compile_plan(
        &self,
        model: &OnnxModel,
        input_shape: &[usize],
        output_shape: Option<&[usize]>,
    ) -> Result<CompiledInferencePlan, InferenceError> {
        validate_shape(input_shape)?;
        if let Some(shape) = output_shape {
            validate_shape(shape)?;
        }
        let provider = resolve_provider(&self.provider_policy, model.capabilities.available())?;
        if self.placement == InferencePlacement::DeviceInterop {
            return Err(InferenceError::UnsupportedPlacement {
                placement: self.placement,
            });
        }
        let input_bytes = element_count(input_shape)?
            .checked_mul(ScalarType::F32.byte_size())
            .ok_or(InferenceError::PlanSizeOverflow)?;
        let output_bytes = output_shape
            .map(element_count)
            .transpose()?
            .map(|count| {
                count
                    .checked_mul(ScalarType::F32.byte_size())
                    .ok_or(InferenceError::PlanSizeOverflow)
            })
            .transpose()?;
        Ok(CompiledInferencePlan {
            key: InferencePlanKey {
                model_hash: model.descriptor.model_hash,
                signature_hash: self.signature_hash(),
                input_shape: input_shape.to_vec(),
                output_shape: output_shape.unwrap_or_default().to_vec(),
                provider,
                placement: self.placement,
                runtime_abi: RUNTIME_ABI,
            },
            input_bytes,
            output_bytes,
        })
    }

    /// Returns the stable signature hash used by the neutral graph identity.
    pub fn signature_hash(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(self.input.name.as_bytes());
        hasher.update(format!("{:?}", self.input.layout).as_bytes());
        if let Some(output) = &self.output {
            hasher.update(output.name.as_bytes());
            hasher.update(format!("{:?}", output.layout).as_bytes());
        }
        hasher.finalize().into()
    }

    /// Invokes a loaded model through owned host tensors.
    pub fn run(
        &self,
        model: &OnnxModel,
        input: &Tensor,
    ) -> Result<(Tensor, InferenceReport), InferenceError> {
        if input.scalar_type() != ScalarType::F32 {
            return Err(InferenceError::UnsupportedScalarType {
                scalar: input.scalar_type(),
            });
        }
        let conversion_start = Instant::now();
        let converted_input = if input.layout() == &self.input.layout {
            None
        } else {
            Some(input.to_layout(self.input.layout.clone())?)
        };
        let runtime_input = converted_input.as_ref().unwrap_or(input);
        let input_bytes = converted_input.as_ref().map_or(0, Tensor::byte_len);
        let conversion_nanos = conversion_start.elapsed().as_nanos();
        self.run_host_bytes(
            model,
            runtime_input.shape(),
            runtime_input.bytes(),
            input_bytes,
            conversion_nanos,
        )
    }

    fn run_host_bytes(
        &self,
        model: &OnnxModel,
        input_shape: &[usize],
        input_bytes: &[u8],
        prior_materialized_bytes: usize,
        prior_conversion_nanos: u128,
    ) -> Result<(Tensor, InferenceReport), InferenceError> {
        if self.placement != InferencePlacement::HostStaging {
            return Err(InferenceError::UnsupportedPlacement {
                placement: self.placement,
            });
        }
        let provider = resolve_provider(&self.provider_policy, model.capabilities.available())?;
        let fell_back = matches!(
            self.provider_policy,
            ProviderPolicy::Preferred(ref providers) if providers.first() != Some(&provider)
        );
        Tensor::validate_byte_view(
            ScalarType::F32,
            input_shape,
            &self.input.layout,
            input_bytes,
        )?;
        let conversion_start = Instant::now();
        let values = prepare_host_f32_input(input_bytes, element_count(input_shape)?);
        let input_materialized_bytes = prior_materialized_bytes + values.materialized_bytes();
        let conversion_nanos = prior_conversion_nanos + conversion_start.elapsed().as_nanos();
        let runtime_start = Instant::now();
        let mut session = model
            .session
            .lock()
            .map_err(|_| InferenceError::SessionPoisoned)?;
        let ort_input = OrtTensorRef::<f32>::from_array_view((input_shape, values.as_slice()))
            .map_err(|error| InferenceError::Runtime {
                message: error.to_string(),
            })?;
        let outputs = session
            .run(ort::inputs![self.input.name.as_str() => ort_input])
            .map_err(|error| InferenceError::Runtime {
                message: error.to_string(),
            })?;
        let output_name = self.output.as_ref().map(|binding| binding.name.as_str());
        let output_value = match output_name {
            Some(name) => outputs
                .get(name)
                .ok_or_else(|| InferenceError::OutputNotFound {
                    name: name.to_owned(),
                })?,
            None => {
                let name = outputs.keys().next().ok_or(InferenceError::NoOutputs)?;
                outputs.get(name).ok_or(InferenceError::NoOutputs)?
            }
        };
        let (shape, values) =
            output_value
                .try_extract_tensor::<f32>()
                .map_err(|error| InferenceError::Runtime {
                    message: error.to_string(),
                })?;
        let output_layout = self.output.as_ref().map_or_else(
            || self.input.layout.clone(),
            |binding| binding.layout().clone(),
        );
        let output = Tensor::f32(
            shape.iter().map(|value| *value as usize).collect(),
            output_layout,
            values.to_vec(),
        )?;
        let output_bytes = output.byte_len();
        Ok((
            output,
            InferenceReport {
                provider,
                placement: self.placement,
                transfer: TransferMetrics {
                    input_bytes: input_materialized_bytes,
                    output_bytes,
                    conversion_nanos,
                },
                inference_nanos: runtime_start.elapsed().as_nanos(),
                fell_back,
                decision: ExecutionDecision {
                    requested_provider: onnx_requested_provider(&self.provider_policy),
                    actual_provider: provider,
                    requested_placement: GraphInferencePlacement::HostStaging,
                    actual_placement: GraphInferencePlacement::HostStaging,
                    input_copies: 1,
                    output_copies: 1,
                    fell_back,
                },
                plan_reused: false,
            },
        ))
    }
}

/// A model session with MotionForge-owned identity and runtime-private state.
pub struct OnnxModel {
    descriptor: ModelDescriptor,
    capabilities: ProviderCapabilities,
    provider: ProviderKind,
    session: Mutex<Session>,
}

impl std::fmt::Debug for OnnxModel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OnnxModel")
            .field("descriptor", &self.descriptor)
            .field("capabilities", &self.capabilities)
            .finish_non_exhaustive()
    }
}

impl OnnxModel {
    /// Loads an ONNX model from disk using the explicitly configured runtime policy.
    pub fn load(path: impl AsRef<Path>, config: RuntimeConfig) -> Result<Self, InferenceError> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|error| InferenceError::ModelRead {
            path: path.display().to_string(),
            message: error.to_string(),
        })?;
        let environment = runtime_environment(config.runtime_path.as_deref())?;
        let available = advertised_providers(&config.provider_policy)?;
        let provider = resolve_provider(&config.provider_policy, &available).map_err(|error| {
            if matches!(
                error,
                InferenceError::RequiredProviderUnavailable {
                    provider: ProviderKind::CoreMl
                }
            ) {
                if cfg!(feature = "coreml") {
                    InferenceError::CoreMlUnavailable {
                        message:
                            "the supplied ONNX Runtime does not advertise CoreMLExecutionProvider"
                                .into(),
                    }
                } else {
                    InferenceError::CoreMlFeatureDisabled
                }
            } else {
                error
            }
        })?;
        let mut builder =
            Session::builder(&environment).map_err(|error| InferenceError::Runtime {
                message: error.to_string(),
            })?;
        if provider == ProviderKind::CoreMl {
            #[cfg(feature = "coreml")]
            {
                builder = builder
                    .with_execution_providers([ort::ep::CoreML::default()
                        .with_compute_units(ort::ep::coreml::ComputeUnits::All)
                        .build()
                        .error_on_failure()])
                    .map_err(|error| InferenceError::CoreMlRegistration {
                        message: error.to_string(),
                    })?;
            }
            #[cfg(not(feature = "coreml"))]
            return Err(InferenceError::CoreMlFeatureDisabled);
        }
        if provider == ProviderKind::Cuda {
            #[cfg(feature = "cuda")]
            {
                builder = builder
                    .with_execution_providers([ort::ep::CUDA::default().build().error_on_failure()])
                    .map_err(|error| InferenceError::ProviderRegistration {
                        provider,
                        message: error.to_string(),
                    })?;
            }
            #[cfg(not(feature = "cuda"))]
            return Err(InferenceError::ProviderFeatureDisabled { provider });
        }
        if provider == ProviderKind::TensorRt {
            #[cfg(feature = "tensorrt")]
            {
                builder = builder
                    .with_execution_providers([ort::ep::TensorRT::default()
                        .build()
                        .error_on_failure()])
                    .map_err(|error| InferenceError::ProviderRegistration {
                        provider,
                        message: error.to_string(),
                    })?;
            }
            #[cfg(not(feature = "tensorrt"))]
            return Err(InferenceError::ProviderFeatureDisabled { provider });
        }
        if provider == ProviderKind::WebGpu {
            #[cfg(feature = "webgpu")]
            {
                builder = builder
                    .with_execution_providers([ort::ep::WebGPU::default()
                        .build()
                        .error_on_failure()])
                    .map_err(|error| InferenceError::ProviderRegistration {
                        provider,
                        message: error.to_string(),
                    })?;
            }
            #[cfg(not(feature = "webgpu"))]
            return Err(InferenceError::ProviderFeatureDisabled { provider });
        }
        let session =
            builder
                .commit_from_memory(&bytes)
                .map_err(|error| InferenceError::Runtime {
                    message: error.to_string(),
                })?;
        Ok(Self {
            descriptor: ModelDescriptor::from_bytes(
                path.file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("model"),
                &bytes,
            ),
            capabilities: ProviderCapabilities::new(available),
            provider,
            session: Mutex::new(session),
        })
    }

    /// Returns the model descriptor and artifact hash.
    pub const fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    /// Returns the provider selected when the runtime session was loaded.
    pub const fn provider(&self) -> ProviderKind {
        self.provider
    }

    /// Starts a model-bound graph inference operation.
    pub fn inference(&self) -> InferenceOpBuilder<'_> {
        InferenceOpBuilder {
            model: self,
            input: None,
            outputs: Vec::new(),
            placement: InferencePlacement::HostStaging,
            provider_policy: ProviderPolicy::Auto,
        }
    }

    /// Runs a single-input model through the same host-staged execution path used by graph
    /// segments. The first model output is selected; graph operations should be used when named
    /// multi-output bindings are required.
    pub fn run(
        &self,
        input_name: impl Into<String>,
        input: &Tensor,
    ) -> Result<(Tensor, InferenceReport), InferenceError> {
        let node = InferenceNode::new(TensorBinding::new(input_name, input.layout().clone())?);
        node.run(self, input)
    }

    /// Returns runtime capabilities selected for this model.
    pub const fn capabilities(&self) -> &ProviderCapabilities {
        &self.capabilities
    }
}

fn advertised_providers(policy: &ProviderPolicy) -> Result<Vec<ProviderKind>, InferenceError> {
    let mut available = vec![ProviderKind::Cpu];
    for provider in requested_providers(policy) {
        match provider {
            ProviderKind::CoreMl =>
            {
                #[cfg(feature = "coreml")]
                if coreml_is_available()? {
                    available.push(provider);
                }
            }
            ProviderKind::Cuda => {
                #[cfg(feature = "cuda")]
                available.push(provider);
            }
            ProviderKind::TensorRt => {
                #[cfg(feature = "tensorrt")]
                available.push(provider);
            }
            ProviderKind::WebGpu => {
                #[cfg(feature = "webgpu")]
                available.push(provider);
            }
            ProviderKind::Cpu | ProviderKind::DirectMl | ProviderKind::OpenVino => {}
        }
    }
    available.sort_by_key(|provider| *provider as u8);
    available.dedup();
    Ok(available)
}

fn requested_providers(policy: &ProviderPolicy) -> Vec<ProviderKind> {
    match policy {
        ProviderPolicy::Required(provider) | ProviderPolicy::RequiredWithSync { provider, .. } => {
            vec![*provider]
        }
        ProviderPolicy::Preferred(providers) => providers.clone(),
        ProviderPolicy::Auto => vec![ProviderKind::Cpu],
    }
}

pub(crate) fn resolve_provider(
    policy: &ProviderPolicy,
    available: &[ProviderKind],
) -> Result<ProviderKind, InferenceError> {
    match policy {
        ProviderPolicy::Required(provider) | ProviderPolicy::RequiredWithSync { provider, .. } => {
            if available.contains(provider) {
                Ok(*provider)
            } else {
                Err(InferenceError::RequiredProviderUnavailable {
                    provider: *provider,
                })
            }
        }
        ProviderPolicy::Preferred(providers) => providers
            .iter()
            .find(|provider| available.contains(provider))
            .copied()
            .ok_or(InferenceError::NoPreferredProviderAvailable),
        ProviderPolicy::Auto => available
            .first()
            .copied()
            .ok_or(InferenceError::NoProviderAvailable),
    }
}

#[cfg(feature = "coreml")]
fn coreml_is_available() -> Result<bool, InferenceError> {
    ort::ep::CoreML::is_available().map_err(|error| InferenceError::CoreMlAvailability {
        message: error.to_string(),
    })
}

/// A CPU ONNX Runtime adapter implementing the neutral host-staged external executor contract.
pub struct OnnxExternalExecutor {
    model: OnnxModel,
    node: Option<InferenceNode>,
    provider: ProviderKind,
    plan_cache: InferencePlanCache,
}

impl OnnxExternalExecutor {
    /// Advertises the CPU adapter's actual interop capabilities.
    ///
    /// The adapter owns host tensors and backend staging only. It deliberately advertises no
    /// provider-visible device allocation, I/O binding, or native synchronization primitive.
    pub fn cpu_capabilities() -> ExternalProviderCapabilities {
        ExternalProviderCapabilities {
            provider: fluxen_gpu::ProviderKind::Cpu,
            device: fluxen_gpu::DeviceIdentity {
                api: BackendApi::Cpu,
                adapter: [0; 32],
                device: [0; 32],
                driver: [0; 32],
            },
            memory: vec![ExternalMemoryKind::Host, ExternalMemoryKind::BackendStaging],
            synchronization: vec![SyncMechanism::HostWait],
            io_binding: IoBindingCapabilities {
                inputs: false,
                outputs: false,
                aliases: false,
            },
            tensors: TensorInteropCapabilities {
                scalar_types: vec![ScalarType::F32],
                layouts: vec![fluxen_core::TensorLayout::NHWC],
                supports_strides: false,
            },
            capability_revision: Sha256::digest(RUNTIME_ABI.as_bytes()).into(),
        }
    }

    /// Resolves a graph request against the CPU host-staging capabilities.
    ///
    /// A required device-interoperability request fails before runtime execution. A preferred
    /// request receives an explicit host-staging fallback with its copy counts.
    pub fn negotiate_graph_execution(
        provider: &fluxen_gpu::ProviderPolicy,
        placement: GraphInferencePlacement,
    ) -> Result<ExecutionDecision, InferenceError> {
        if !pass_uses_cpu(provider) {
            return Err(InferenceError::UnsupportedGraphProvider {
                provider: graph_provider_name(provider),
            });
        }
        if placement == GraphInferencePlacement::HostStaging {
            let actual_provider = ProviderKind::Cpu;
            let requested_provider = graph_requested_provider(provider);
            return Ok(ExecutionDecision {
                requested_provider,
                actual_provider,
                requested_placement: placement,
                actual_placement: placement,
                input_copies: 1,
                output_copies: 1,
                fell_back: requested_provider.is_some_and(|requested| requested != actual_provider),
            });
        }

        let strictness = match provider {
            fluxen_gpu::ProviderPolicy::Required(_)
            | fluxen_gpu::ProviderPolicy::RequiredWithSync { .. } => ZeroCopyStrictness::Required,
            fluxen_gpu::ProviderPolicy::Preferred(_) | fluxen_gpu::ProviderPolicy::Auto => {
                ZeroCopyStrictness::Preferred
            }
        };
        let request = ZeroCopyRequest {
            provider: provider.clone(),
            device: Self::cpu_capabilities().device,
            strictness,
            input_bindings: Vec::new(),
            output_bindings: Vec::new(),
        };
        let plan = request.negotiate(&Self::cpu_capabilities())?;
        let actual = plan.actual_placement();
        Ok(ExecutionDecision {
            requested_provider: graph_requested_provider(provider),
            actual_provider: ProviderKind::Cpu,
            requested_placement: placement,
            actual_placement: actual,
            input_copies: usize::from(actual == GraphInferencePlacement::HostStaging),
            output_copies: usize::from(actual == GraphInferencePlacement::HostStaging),
            fell_back: plan.fell_back(),
        })
    }

    /// Creates an executor after resolving the node policy against the loaded model.
    pub fn new(model: OnnxModel, node: InferenceNode) -> Result<Self, InferenceError> {
        let provider = resolve_provider(&node.provider_policy, model.capabilities.available())?;
        if node.placement != InferencePlacement::HostStaging {
            return Err(InferenceError::UnsupportedPlacement {
                placement: node.placement,
            });
        }
        if provider != model.provider {
            return Err(InferenceError::LoadedProviderMismatch {
                requested: provider,
                loaded: model.provider,
            });
        }
        Ok(Self {
            model,
            node: Some(node),
            provider,
            plan_cache: InferencePlanCache::new(),
        })
    }

    /// Creates a host-staged executor for model-bound graph operations.
    ///
    /// This adapter currently requires a model session loaded with the CPU provider. Binding names
    /// and descriptors are taken from each graph operation created by `OnnxModel::inference`.
    pub fn for_graph(model: OnnxModel) -> Result<Self, InferenceError> {
        if model.provider != ProviderKind::Cpu {
            return Err(InferenceError::UnsupportedGraphProvider {
                provider: format!("loaded provider {:?}", model.provider),
            });
        }
        Ok(Self {
            provider: model.provider,
            model,
            node: None,
            plan_cache: InferencePlanCache::new(),
        })
    }

    /// Returns the provider selected when the executor was constructed.
    pub const fn provider(&self) -> ProviderKind {
        self.provider
    }

    /// Returns the placement used by this executor.
    pub const fn placement(&self) -> InferencePlacement {
        InferencePlacement::HostStaging
    }

    /// Executes a graph pass through host staging and returns its placement decision.
    pub fn execute_host_staged_with_report(
        &mut self,
        pass: &ExternalInferencePass,
        inputs: &[HostTensorPayload],
    ) -> Result<(Vec<HostTensorPayload>, InferenceReport), InferenceError> {
        if self.node.is_none() {
            return self.execute_graph_operation(pass, inputs);
        }
        let node = self.node.as_ref().expect("legacy node was checked");
        let expected_identity = self.model.descriptor.operation_identity(node);
        if pass.identity != expected_identity {
            return Err(InferenceError::OperationIdentityMismatch);
        }
        if !pass_uses_cpu(&pass.provider) {
            return Err(InferenceError::UnsupportedGraphProvider {
                provider: graph_provider_name(&pass.provider),
            });
        }
        let decision = Self::negotiate_graph_execution(&pass.provider, pass.placement)?;
        let binding = pass
            .inputs
            .iter()
            .find(|binding| binding.name == node.input.name)
            .ok_or_else(|| InferenceError::InputNotFound {
                name: node.input.name.clone(),
            })?;
        let payload = inputs
            .iter()
            .find(|payload| payload.tensor() == binding.tensor)
            .ok_or_else(|| InferenceError::HostInputMissing {
                tensor: binding.tensor.index(),
            })?;
        if payload.descriptor() != &binding.descriptor {
            return Err(InferenceError::HostInputDescriptorMismatch);
        }
        if binding.descriptor.scalar != ScalarType::F32 {
            return Err(InferenceError::UnsupportedScalarType {
                scalar: binding.descriptor.scalar,
            });
        }
        let input_shape = static_shape(&binding.descriptor)?;
        let cache_size = self.plan_cache.len();
        self.plan_cache
            .get_or_compile(&self.model, node, &input_shape, None)?;
        let (output, mut report) =
            node.run_host_bytes(&self.model, &input_shape, payload.bytes(), 0, 0)?;
        report.decision = decision;
        report.fell_back = report.decision.fell_back;
        report.plan_reused = self.plan_cache.len() == cache_size;
        let output_binding = pass
            .outputs
            .iter()
            .find(|binding| {
                Some(binding.name.as_str())
                    == node.output.as_ref().map(|output| output.name.as_str())
            })
            .or_else(|| pass.outputs.first())
            .ok_or(InferenceError::NoOutputs)?;
        let output = HostTensorPayload::from_binding(output_binding, output.into_bytes())
            .map_err(InferenceError::HostPayload)?;
        Ok((vec![output], report))
    }

    fn execute_graph_operation(
        &mut self,
        pass: &ExternalInferencePass,
        inputs: &[HostTensorPayload],
    ) -> Result<(Vec<HostTensorPayload>, InferenceReport), InferenceError> {
        if pass.operation != "onnx.inference"
            || pass.identity.model_hash != *self.model.descriptor.model_hash().as_bytes()
            || pass.identity.signature_hash != signature_hash_for_external_pass(pass)?
            || pass.identity.runtime_abi != RUNTIME_ABI
        {
            return Err(InferenceError::OperationIdentityMismatch);
        }
        if !pass_uses_cpu(&pass.provider) {
            return Err(InferenceError::UnsupportedGraphProvider {
                provider: graph_provider_name(&pass.provider),
            });
        }
        let decision = Self::negotiate_graph_execution(&pass.provider, pass.placement)?;
        let [binding] = pass.inputs.as_slice() else {
            return Err(InferenceError::UnsupportedGraphInputCount {
                actual: pass.inputs.len(),
            });
        };
        let payload = inputs
            .iter()
            .find(|payload| payload.tensor() == binding.tensor)
            .ok_or_else(|| InferenceError::HostInputMissing {
                tensor: binding.tensor.index(),
            })?;
        if payload.descriptor() != &binding.descriptor {
            return Err(InferenceError::HostInputDescriptorMismatch);
        }
        if binding.descriptor.scalar != ScalarType::F32 {
            return Err(InferenceError::UnsupportedScalarType {
                scalar: binding.descriptor.scalar,
            });
        }

        let input_shape = static_shape(&binding.descriptor)?;
        let conversion_start = Instant::now();
        let input_values = prepare_host_f32_input(payload.bytes(), element_count(&input_shape)?);
        let conversion_nanos = conversion_start.elapsed().as_nanos();
        let runtime_input =
            OrtTensorRef::<f32>::from_array_view((input_shape.as_slice(), input_values.as_slice()))
                .map_err(|error| InferenceError::Runtime {
                    message: error.to_string(),
                })?;
        let runtime_start = Instant::now();
        let (host_outputs, output_bytes) = {
            let mut session = self
                .model
                .session
                .lock()
                .map_err(|_| InferenceError::SessionPoisoned)?;
            let outputs = session
                .run(ort::inputs![binding.name.as_str() => runtime_input])
                .map_err(|error| InferenceError::Runtime {
                    message: error.to_string(),
                })?;
            let mut host_outputs = Vec::with_capacity(pass.outputs.len());
            let mut output_bytes = 0usize;
            for output in &pass.outputs {
                if output.descriptor.scalar != ScalarType::F32 {
                    return Err(InferenceError::UnsupportedScalarType {
                        scalar: output.descriptor.scalar,
                    });
                }
                let value = outputs.get(output.name.as_str()).ok_or_else(|| {
                    InferenceError::OutputNotFound {
                        name: output.name.clone(),
                    }
                })?;
                let (shape, values) =
                    value
                        .try_extract_tensor::<f32>()
                        .map_err(|error| InferenceError::Runtime {
                            message: error.to_string(),
                        })?;
                let actual_shape = shape
                    .iter()
                    .map(|dimension| *dimension as usize)
                    .collect::<Vec<_>>();
                let expected_shape = static_shape(&output.descriptor)?;
                if actual_shape != expected_shape {
                    return Err(InferenceError::OutputShapeMismatch {
                        name: output.name.clone(),
                        expected: expected_shape,
                        actual: actual_shape,
                    });
                }
                let bytes = output_f32_bytes(values);
                output_bytes = output_bytes.saturating_add(bytes.len());
                host_outputs.push(
                    HostTensorPayload::from_binding(output, bytes)
                        .map_err(InferenceError::HostPayload)?,
                );
            }
            (host_outputs, output_bytes)
        };
        let report = InferenceReport {
            provider: self.provider,
            placement: InferencePlacement::HostStaging,
            transfer: TransferMetrics {
                input_bytes: input_values.materialized_bytes(),
                output_bytes,
                conversion_nanos,
            },
            inference_nanos: runtime_start.elapsed().as_nanos(),
            fell_back: decision.fell_back,
            decision: ExecutionDecision {
                output_copies: pass.outputs.len(),
                ..decision
            },
            plan_reused: false,
        };
        Ok((host_outputs, report))
    }
}

impl ExternalPassExecutor for OnnxExternalExecutor {
    type Error = InferenceError;

    fn execute(
        &mut self,
        _pass: &ExternalInferencePass,
        _lease: &ExternalResourceLease,
    ) -> Result<(), Self::Error> {
        Err(InferenceError::HostInputsRequired)
    }

    fn execute_host_staged(
        &mut self,
        pass: &ExternalInferencePass,
        _lease: &ExternalResourceLease,
        inputs: &[HostTensorPayload],
    ) -> Result<Vec<HostTensorPayload>, Self::Error> {
        self.execute_host_staged_with_report(pass, inputs)
            .map(|(outputs, _report)| outputs)
    }
}

fn static_shape(descriptor: &fluxen_gpu::TensorDescriptor) -> Result<Vec<usize>, InferenceError> {
    match &descriptor.shape {
        fluxen_gpu::TensorShape::Static(shape) => Ok(shape.clone()),
        fluxen_gpu::TensorShape::Symbolic(_) => Err(InferenceError::SymbolicShapeUnsupported),
    }
}

enum HostF32Input<'a> {
    Borrowed(&'a [f32]),
    Owned(Vec<f32>),
}

impl HostF32Input<'_> {
    fn as_slice(&self) -> &[f32] {
        match self {
            Self::Borrowed(values) => values,
            Self::Owned(values) => values,
        }
    }

    fn materialized_bytes(&self) -> usize {
        match self {
            Self::Borrowed(_) => 0,
            Self::Owned(values) => values.len() * std::mem::size_of::<f32>(),
        }
    }
}

fn prepare_host_f32_input(bytes: &[u8], expected_elements: usize) -> HostF32Input<'_> {
    if let Ok(values) = bytemuck::try_cast_slice::<u8, f32>(bytes)
        && values.len() == expected_elements
    {
        return HostF32Input::Borrowed(values);
    }

    let values = bytes
        .as_chunks::<{ std::mem::size_of::<f32>() }>()
        .0
        .iter()
        .map(|chunk| f32::from_ne_bytes(*chunk))
        .collect();
    HostF32Input::Owned(values)
}

fn output_f32_bytes(values: &[f32]) -> Vec<u8> {
    bytemuck::cast_slice(values).to_vec()
}

fn validate_shape(shape: &[usize]) -> Result<(), InferenceError> {
    if shape.is_empty() || shape.contains(&0) {
        return Err(InferenceError::InvalidPlanShape {
            shape: shape.to_vec(),
        });
    }
    Ok(())
}

fn element_count(shape: &[usize]) -> Result<usize, InferenceError> {
    shape.iter().try_fold(1usize, |count, dimension| {
        count
            .checked_mul(*dimension)
            .ok_or(InferenceError::PlanSizeOverflow)
    })
}

fn map_placement(placement: InferencePlacement) -> GraphInferencePlacement {
    placement
}

fn same_layout(graph: fluxen_core::TensorLayout, onnx: TensorLayout) -> bool {
    graph == onnx
}

fn map_provider_policy(policy: &ProviderPolicy) -> fluxen_gpu::ProviderPolicy {
    policy.clone()
}

fn pass_uses_cpu(policy: &fluxen_gpu::ProviderPolicy) -> bool {
    match policy {
        fluxen_gpu::ProviderPolicy::Required(provider) => {
            *provider == fluxen_gpu::ProviderKind::Cpu
        }
        fluxen_gpu::ProviderPolicy::RequiredWithSync { provider, .. } => {
            *provider == fluxen_gpu::ProviderKind::Cpu
        }
        fluxen_gpu::ProviderPolicy::Preferred(providers) => {
            providers.contains(&fluxen_gpu::ProviderKind::Cpu)
        }
        fluxen_gpu::ProviderPolicy::Auto => true,
    }
}

fn graph_provider_name(policy: &fluxen_gpu::ProviderPolicy) -> String {
    format!("{policy:?}")
}

fn graph_requested_provider(policy: &fluxen_gpu::ProviderPolicy) -> Option<ProviderKind> {
    match policy {
        fluxen_gpu::ProviderPolicy::Required(provider)
        | fluxen_gpu::ProviderPolicy::RequiredWithSync { provider, .. } => {
            Some(map_graph_provider(*provider))
        }
        fluxen_gpu::ProviderPolicy::Preferred(providers) => {
            providers.first().copied().map(map_graph_provider)
        }
        fluxen_gpu::ProviderPolicy::Auto => None,
    }
}

fn onnx_requested_provider(policy: &ProviderPolicy) -> Option<ProviderKind> {
    match policy {
        ProviderPolicy::Required(provider) | ProviderPolicy::RequiredWithSync { provider, .. } => {
            Some(*provider)
        }
        ProviderPolicy::Preferred(providers) => providers.first().copied(),
        ProviderPolicy::Auto => None,
    }
}

fn inference_signature_hash(
    input_name: &str,
    input_descriptor: &TensorDescriptor,
    outputs: &[InferenceOutputSpec],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(input_name.as_bytes());
    hasher.update(format!("{input_descriptor:?}").as_bytes());
    for output in outputs {
        hasher.update(output.name.as_bytes());
        hasher.update(format!("{:?}", output.descriptor).as_bytes());
    }
    hasher.finalize().into()
}

fn signature_hash_for_external_pass(
    pass: &ExternalInferencePass,
) -> Result<[u8; 32], InferenceError> {
    let [input] = pass.inputs.as_slice() else {
        return Err(InferenceError::UnsupportedGraphInputCount {
            actual: pass.inputs.len(),
        });
    };
    if pass.outputs.is_empty() {
        return Err(InferenceError::NoOutputs);
    }
    let outputs = pass
        .outputs
        .iter()
        .map(|binding| InferenceOutputSpec {
            name: binding.name.clone(),
            descriptor: binding.descriptor.clone(),
        })
        .collect::<Vec<_>>();
    Ok(inference_signature_hash(
        &input.name,
        &input.descriptor,
        &outputs,
    ))
}

fn map_graph_provider(provider: fluxen_gpu::ProviderKind) -> ProviderKind {
    match provider {
        fluxen_gpu::ProviderKind::Cpu => ProviderKind::Cpu,
        fluxen_gpu::ProviderKind::Cuda => ProviderKind::Cuda,
        fluxen_gpu::ProviderKind::TensorRt => ProviderKind::TensorRt,
        fluxen_gpu::ProviderKind::DirectMl => ProviderKind::DirectMl,
        fluxen_gpu::ProviderKind::CoreMl => ProviderKind::CoreMl,
        fluxen_gpu::ProviderKind::OpenVino => ProviderKind::OpenVino,
        fluxen_gpu::ProviderKind::WebGpu => ProviderKind::WebGpu,
    }
}

fn panic_message(panic: Box<dyn std::any::Any + Send>) -> String {
    if let Some(message) = panic.downcast_ref::<&str>() {
        (*message).to_owned()
    } else if let Some(message) = panic.downcast_ref::<String>() {
        message.clone()
    } else {
        "ONNX Runtime initialization panicked".into()
    }
}

#[cfg(test)]
mod graph_signature_tests {
    use super::*;
    use fluxen_gpu::{
        ExternalTensorBinding, InferencePlacement as GraphPlacement, ProviderKind as GraphProvider,
        ProviderPolicy as GraphProviderPolicy, TensorMemory, TensorShape,
    };

    #[test]
    fn attached_graph_signature_is_reconstructed_from_its_bindings() {
        let descriptor = TensorDescriptor {
            scalar: ScalarType::F32,
            shape: TensorShape::Static(vec![1, 1, 1, 4]),
            layout: TensorLayout::NHWC,
            strides: vec![16, 16, 16, 4],
            alignment: 16,
            memory: TensorMemory::Host,
        };
        let mut graph = RenderGraph::new();
        let input = graph
            .import_tensor(TensorResource::new("input", descriptor.clone()))
            .unwrap();
        let output = graph
            .create_tensor(TensorResource::new("output", descriptor.clone()))
            .unwrap();
        let output_specs = vec![InferenceOutputSpec {
            name: "output".into(),
            descriptor: descriptor.clone(),
        }];
        let expected = inference_signature_hash("input", &descriptor, &output_specs);
        let model = ModelDescriptor::from_bytes("test", b"deterministic model identity");
        let pass = ExternalInferencePass {
            label: "onnx.test".into(),
            operation: "onnx.inference".into(),
            identity: model.operation_identity_for_signature(expected),
            inputs: vec![ExternalTensorBinding {
                name: "input".into(),
                tensor: input,
                descriptor: descriptor.clone(),
            }],
            outputs: vec![ExternalTensorBinding {
                name: "output".into(),
                tensor: output,
                descriptor,
            }],
            provider: GraphProviderPolicy::required(GraphProvider::Cpu),
            placement: GraphPlacement::HostStaging,
        };

        assert_eq!(signature_hash_for_external_pass(&pass).unwrap(), expected);
    }
}

#[cfg(test)]
mod host_tensor_input_tests {
    use super::*;

    #[test]
    fn aligned_host_f32_bytes_are_borrowed_without_changing_bits() {
        let values = [1.25_f32, -0.0, f32::from_bits(0x7fc0_1234)];
        let bytes: &[u8] = bytemuck::cast_slice(&values);

        match prepare_host_f32_input(bytes, values.len()) {
            HostF32Input::Borrowed(actual) => assert_eq!(
                actual
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                values.map(f32::to_bits)
            ),
            HostF32Input::Owned(_) => panic!("aligned host bytes should use the borrowed path"),
        }
    }

    #[test]
    fn unaligned_host_f32_bytes_use_the_safe_native_endian_copy_path() {
        let values = [1.25_f32, -0.0, f32::from_bits(0x7fc0_1234)];
        let source: &[u8] = bytemuck::cast_slice(&values);
        let mut storage = Vec::with_capacity(source.len() + 1);
        storage.push(0);
        storage.extend_from_slice(source);

        match prepare_host_f32_input(&storage[1..], values.len()) {
            HostF32Input::Owned(actual) => assert_eq!(
                actual
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                values.map(f32::to_bits)
            ),
            HostF32Input::Borrowed(_) => panic!("offset host bytes must use the copy path"),
        }
    }
}

#[cfg(test)]
mod host_tensor_output_tests {
    use super::*;

    #[test]
    fn output_f32_bytes_preserve_native_endian_bit_patterns() {
        let values = [
            1.25_f32,
            -0.0,
            f32::from_bits(0x7fc0_1234),
            f32::from_bits(0xff80_0000),
        ];
        let expected = values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect::<Vec<_>>();

        assert_eq!(output_f32_bytes(&values), expected);
    }
}

/// Typed failures while attaching a model-bound inference operation to a graph.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum InferenceBuildError {
    /// The graph rejected a resource or pass declaration.
    #[error("inference graph attachment failed: {0}")]
    Graph(#[from] GraphError),
    /// No model input was bound.
    #[error("inference operation requires an input binding")]
    MissingInput,
    /// No model outputs were declared.
    #[error("inference operation requires at least one output binding")]
    MissingOutputs,
    /// A binding or output name is empty or repeated.
    #[error("inference output binding {name:?} is empty or duplicated")]
    EmptyOrDuplicateOutput {
        /// Output name that was empty or repeated.
        name: String,
    },
    /// An input or output binding name is empty.
    #[error("inference input binding name cannot be empty")]
    EmptyBindingName,
}

/// Typed failures from model loading, policy negotiation, conversion, and inference.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum InferenceError {
    /// A required execution provider was not available.
    #[error("required provider {provider:?} is unavailable")]
    RequiredProviderUnavailable {
        /// Provider required by the selection policy.
        provider: ProviderKind,
    },
    /// A loaded session does not match the operation's required provider.
    #[error("model session was loaded with {loaded:?}, but the operation requires {requested:?}")]
    LoadedProviderMismatch {
        /// Provider required by the operation.
        requested: ProviderKind,
        /// Provider used to load the session.
        loaded: ProviderKind,
    },
    /// None of the preferred providers was available.
    #[error("no preferred provider is available")]
    NoPreferredProviderAvailable,
    /// Provider selection could not find any available provider.
    #[error("no execution provider is available")]
    NoProviderAvailable,
    /// The requested execution placement is unsupported by this path.
    #[error("inference placement {placement:?} is not supported")]
    UnsupportedPlacement {
        /// Placement rejected by the runtime.
        placement: InferencePlacement,
    },
    /// The plan's tensor shape is empty or has a zero dimension.
    #[error("inference shape {shape:?} is empty or contains a zero dimension")]
    InvalidPlanShape {
        /// Rejected shape in dimension order.
        shape: Vec<usize>,
    },
    /// The plan's checked size exceeds the host address space.
    #[error("inference plan size overflows the host address space")]
    PlanSizeOverflow,
    /// The tensor scalar type is unsupported by this ONNX path.
    #[error("tensor scalar type {scalar:?} is not supported by the first ONNX path")]
    UnsupportedScalarType {
        /// Rejected scalar type.
        scalar: ScalarType,
    },
    /// A binding has an empty name.
    #[error("binding name cannot be empty")]
    EmptyBindingName,
    /// A requested output name was not returned by the model.
    #[error("model output {name} was not found")]
    OutputNotFound {
        /// Requested output name.
        name: String,
    },
    /// The model returned no outputs.
    #[error("model returned no outputs")]
    NoOutputs,
    /// The graph adapter received a number of inputs other than one.
    #[error("the current ONNX graph adapter requires exactly one input, got {actual}")]
    UnsupportedGraphInputCount {
        /// Number of inputs supplied to the adapter.
        actual: usize,
    },
    /// A model output's shape differs from its declared graph binding.
    #[error("model output {name:?} has shape {actual:?}, expected {expected:?}")]
    OutputShapeMismatch {
        /// Name of the mismatched output.
        name: String,
        /// Shape required by the binding.
        expected: Vec<usize>,
        /// Shape returned by the model.
        actual: Vec<usize>,
    },
    /// The ONNX Runtime session mutex was poisoned.
    #[error("ONNX Runtime session mutex is poisoned")]
    SessionPoisoned,
    /// The model file could not be read.
    #[error("could not read ONNX model {path}: {message}")]
    ModelRead {
        /// Model path that could not be read.
        path: String,
        /// Description of the read failure.
        message: String,
    },
    /// ONNX Runtime could not be discovered or loaded.
    #[error("ONNX Runtime is unavailable: {message}")]
    RuntimeUnavailable {
        /// Description of the runtime discovery or loading failure.
        message: String,
    },
    /// An explicit library path disagrees with the runtime already loaded in this process.
    #[error("ONNX Runtime library {requested:?} conflicts with the process library {loaded:?}")]
    RuntimeLibraryConflict {
        /// Canonical path of the newly requested library.
        requested: PathBuf,
        /// Canonical path of the process library, when it could be resolved at discovery.
        loaded: Option<PathBuf>,
    },
    /// An ONNX Runtime operation failed.
    #[error("ONNX Runtime failed: {message}")]
    Runtime {
        /// Runtime-provided error description.
        message: String,
    },
    /// The CoreML adapter was requested without its Cargo feature.
    #[error("CoreML support is disabled; enable the `coreml` feature")]
    CoreMlFeatureDisabled,
    /// The CoreML execution provider is unavailable.
    #[error("CoreML execution provider is unavailable: {message}")]
    CoreMlUnavailable {
        /// Description of why CoreML is unavailable.
        message: String,
    },
    /// The CoreML provider availability query failed.
    #[error("CoreML execution provider availability check failed: {message}")]
    CoreMlAvailability {
        /// Description of the availability query failure.
        message: String,
    },
    /// A provider was requested without its Cargo feature.
    #[error("execution provider {provider:?} support is disabled; enable its Cargo feature")]
    ProviderFeatureDisabled {
        /// Provider whose feature is disabled.
        provider: ProviderKind,
    },
    /// An execution provider failed to register with ONNX Runtime.
    #[error("execution provider {provider:?} registration failed: {message}")]
    ProviderRegistration {
        /// Provider whose registration failed.
        provider: ProviderKind,
        /// Description of the registration failure.
        message: String,
    },
    /// CoreML failed to register with ONNX Runtime.
    #[error("CoreML execution provider registration failed: {message}")]
    CoreMlRegistration {
        /// Description of the registration failure.
        message: String,
    },
    /// A runtime configuration environment variable has an invalid value.
    #[error("environment variable {variable} is invalid: {message}")]
    Environment {
        /// Name of the environment variable.
        variable: &'static str,
        /// Description of the invalid value.
        message: String,
    },
    /// An external operation does not identify the loaded model or node signature.
    #[error("external operation identity does not match the loaded model or node signature")]
    OperationIdentityMismatch,
    /// A required named input is absent from an external pass.
    #[error("external pass does not bind input {name:?}")]
    InputNotFound {
        /// Name of the missing input.
        name: String,
    },
    /// The host payload for a graph tensor was not supplied.
    #[error("host payload for tensor {tensor} was not supplied")]
    HostInputMissing {
        /// Graph-local tensor index whose payload is missing.
        tensor: u32,
    },
    /// A host input payload descriptor does not match its graph binding.
    #[error("host payload descriptor does not match the graph binding")]
    HostInputDescriptorMismatch,
    /// The external executor was invoked without required host inputs.
    #[error("host inputs are required for the ONNX external executor")]
    HostInputsRequired,
    /// The CPU graph adapter does not support the selected provider policy.
    #[error("graph provider policy is not supported by the CPU adapter: {provider}")]
    UnsupportedGraphProvider {
        /// Description of the rejected provider policy.
        provider: String,
    },
    /// Symbolic tensor dimensions are not supported by the CPU adapter.
    #[error("symbolic tensor shapes are not supported by the CPU adapter")]
    SymbolicShapeUnsupported,
    /// Host tensor payload validation failed.
    #[error("host tensor payload is invalid: {0}")]
    HostPayload(HostTensorPayloadError),
    /// Device interoperability negotiation failed.
    #[error("external provider negotiation failed: {0}")]
    Interop(#[from] ZeroCopyError),
    /// Tensor construction or conversion failed.
    #[error(transparent)]
    Tensor(#[from] TensorError),
}
