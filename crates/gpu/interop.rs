//! Backend-neutral contracts for external device-memory interoperability.

use std::{
    error::Error,
    fmt,
    hash::{Hash, Hasher},
};

use fluxen_core::{ScalarType, TensorLayout};

use crate::{
    InferencePlacement, ProviderKind, ProviderPolicy, TensorDescriptor, TensorId, TensorMemory,
};

/// API family used to derive an opaque device identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BackendApi {
    /// The wgpu backend and its selected native adapter.
    Wgpu,
    /// The Dawn implementation of WebGPU.
    DawnWebGpu,
    /// Apple's native Metal API.
    Metal,
    /// NVIDIA's CUDA API.
    Cuda,
    /// Host CPU execution without a device API.
    Cpu,
}

/// Opaque identity of the adapter, device, and driver participating in interop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceIdentity {
    /// API family that produced the identity.
    pub api: BackendApi,
    /// Adapter identity supplied by the backend.
    pub adapter: [u8; 32],
    /// Logical device identity supplied by the backend.
    pub device: [u8; 32],
    /// Driver identity used to distinguish incompatible environments.
    pub driver: [u8; 32],
}

/// Allocation domain that a provider can import or export.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExternalMemoryKind {
    /// Memory accessible to the host CPU.
    Host,
    /// Backend-owned staging memory used for transfers.
    BackendStaging,
    /// A buffer exposed by wgpu.
    WgpuBuffer,
    /// A buffer exposed by Dawn WebGPU.
    DawnBuffer,
    /// A native Metal buffer.
    MetalBuffer,
    /// A CUDA device buffer.
    CudaBuffer,
}

/// Cross-component completion primitive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SyncMechanism {
    /// Completion is observed by waiting on the host.
    HostWait,
    /// A timeline-style synchronization primitive.
    Timeline,
    /// A shared event visible across components.
    SharedEvent,
    /// A CUDA event.
    CudaEvent,
    /// Synchronization is managed by the provider adapter.
    ProviderManaged,
}

/// Capabilities of provider input/output binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IoBindingCapabilities {
    /// Whether model inputs can be bound to external allocations.
    pub inputs: bool,
    /// Whether model outputs can be bound to external allocations.
    pub outputs: bool,
    /// Whether the provider supports bindings that alias an allocation.
    pub aliases: bool,
}

/// Tensor properties accepted by an external provider.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorInteropCapabilities {
    /// Scalar types accepted by the provider.
    pub scalar_types: Vec<ScalarType>,
    /// Tensor layouts accepted by the provider.
    pub layouts: Vec<TensorLayout>,
    /// Whether non-contiguous tensor strides are supported.
    pub supports_strides: bool,
}

/// Runtime capabilities discovered by a concrete provider adapter.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ExternalProviderCapabilities {
    /// Provider that reported these capabilities.
    pub provider: ProviderKind,
    /// Device on which the provider will execute.
    pub device: DeviceIdentity,
    /// Allocation domains the provider can access.
    pub memory: Vec<ExternalMemoryKind>,
    /// Cross-component completion mechanisms the provider supports.
    pub synchronization: Vec<SyncMechanism>,
    /// Supported input and output binding operations.
    pub io_binding: IoBindingCapabilities,
    /// Supported tensor types and layouts.
    pub tensors: TensorInteropCapabilities,
    /// Provider-supplied revision of the discovered capabilities.
    pub capability_revision: [u8; 32],
}

/// Whether interop is mandatory or may use the host-staged fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ZeroCopyStrictness {
    /// Reject the request when device-memory interop cannot be established.
    Required,
    /// Permit a host-staged plan when suitable interop capability is missing.
    Preferred,
}

/// Typed failures for interop negotiation and lifetime validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ZeroCopyError {
    /// The requested device interop plan does not contain required bindings.
    EmptyBindings,
    /// A binding does not identify a valid external allocation.
    MissingAllocationIdentity {
        /// Name of the affected model port.
        name: String,
    },
    /// A device interop binding has no live allocation lease.
    MissingLease {
        /// Name of the affected model port.
        name: String,
    },
    /// The requested device differs from the device providing a resource.
    DeviceMismatch {
        /// Device required by the request.
        requested: Box<DeviceIdentity>,
        /// Device reported by the provider or token.
        available: Box<DeviceIdentity>,
    },
    /// The provider lacks a capability required by a strict request.
    CapabilityMissing {
        /// Provider whose capabilities were inspected.
        provider: ProviderKind,
        /// Explanation of the missing capability.
        reason: String,
    },
    /// A model binding has an incompatible or invalid tensor descriptor.
    TensorDescriptorMismatch {
        /// Name of the affected model port.
        name: String,
        /// Explanation of the descriptor mismatch.
        reason: String,
    },
    /// A synchronization token does not satisfy the expected producer contract.
    SynchronizationPending {
        /// Generation associated with the rejected token.
        generation: u64,
    },
    /// An allocation cannot be retired before completion is recorded.
    CompletionPending {
        /// Allocation still awaiting completion.
        allocation: ExternalAllocationId,
    },
    /// A provider completion token is required for the allocation.
    ProviderCompletionMissing {
        /// Allocation lacking provider completion.
        allocation: ExternalAllocationId,
    },
    /// Lease or synchronization evidence violates the required lifetime.
    InvalidLifetime {
        /// Explanation of the invalid lifetime evidence.
        reason: String,
    },
    /// Lease and binding refer to different allocations.
    AllocationMismatch {
        /// Allocation expected by the binding.
        expected: ExternalAllocationId,
        /// Allocation supplied by the lease.
        actual: ExternalAllocationId,
    },
    /// The provider does not support an aliased binding.
    AliasingUnsupported {
        /// Name of the affected model port.
        name: String,
    },
}

impl fmt::Display for ZeroCopyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyBindings => f.write_str(
                "device interop requires at least one input binding and one output binding",
            ),
            Self::MissingAllocationIdentity { name } => {
                write!(f, "binding {name:?} has no allocation identity")
            }
            Self::MissingLease { name } => {
                write!(f, "binding {name:?} has no live external memory lease")
            }
            Self::DeviceMismatch { .. } => f.write_str("interop device identity does not match"),
            Self::CapabilityMissing { provider, reason } => write!(
                f,
                "provider {provider:?} lacks interop capability: {reason}"
            ),
            Self::TensorDescriptorMismatch { name, reason } => {
                write!(f, "tensor binding {name:?} is incompatible: {reason}")
            }
            Self::SynchronizationPending { generation } => {
                write!(f, "synchronization generation {generation} is not complete")
            }
            Self::CompletionPending { allocation } => {
                write!(f, "allocation {allocation:?} is still in use")
            }
            Self::ProviderCompletionMissing { allocation } => {
                write!(
                    f,
                    "provider completion is missing for allocation {allocation:?}"
                )
            }
            Self::InvalidLifetime { reason } => {
                write!(f, "invalid external allocation lifetime: {reason}")
            }
            Self::AllocationMismatch { expected, actual } => {
                write!(f, "allocation {actual:?} does not match {expected:?}")
            }
            Self::AliasingUnsupported { name } => {
                write!(f, "binding {name:?} aliases an unsupported allocation")
            }
        }
    }
}
impl Error for ZeroCopyError {}

/// Immutable request result after provider capability negotiation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZeroCopyPlan {
    actual: InferencePlacement,
    fallback: bool,
    access: MemoryAccess,
    key: [u8; 32],
}

impl ZeroCopyPlan {
    /// Returns whether execution uses device interop or host staging.
    pub const fn actual_placement(&self) -> InferencePlacement {
        self.actual
    }
    /// Returns the access mode recorded for the negotiated plan.
    pub const fn memory_access(&self) -> MemoryAccess {
        self.access
    }
    /// Returns whether negotiation selected the host-staged fallback.
    pub const fn fell_back(&self) -> bool {
        self.fallback
    }
    /// Returns the originating request's cache key.
    pub const fn cache_key(&self) -> [u8; 32] {
        self.key
    }
}

/// Negotiates an external provider's device-memory path.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ZeroCopyRequest {
    /// Provider selection policy for the invocation.
    pub provider: ProviderPolicy,
    /// Device identity required for both provider and bindings.
    pub device: DeviceIdentity,
    /// Whether unavailable interop is an error or permits host staging.
    pub strictness: ZeroCopyStrictness,
    /// Model input bindings to validate against the provider.
    pub input_bindings: Vec<IoBindingPlan>,
    /// Model output bindings to validate against the provider.
    pub output_bindings: Vec<IoBindingPlan>,
}

impl ZeroCopyRequest {
    /// Resolves placement against provider capabilities and binding lifetime evidence.
    ///
    /// Device mismatches always fail. Preferred interop may fall back to host staging when
    /// capabilities or a binding lease are missing; strict interop returns a typed error.
    pub fn negotiate(
        &self,
        capabilities: &ExternalProviderCapabilities,
    ) -> Result<ZeroCopyPlan, ZeroCopyError> {
        let requested = requested_provider(&self.provider);
        if self.device != capabilities.device {
            return Err(ZeroCopyError::DeviceMismatch {
                requested: Box::new(self.device),
                available: Box::new(capabilities.device),
            });
        }
        if requested.is_some_and(|provider| provider != capabilities.provider) {
            return self.reject_or_fallback(capabilities, "selected provider differs");
        }
        let required_sync = requested_sync(&self.provider);
        let interop_ok = !capabilities.memory.iter().all(|kind| {
            matches!(
                kind,
                ExternalMemoryKind::Host | ExternalMemoryKind::BackendStaging
            )
        }) && capabilities.io_binding.inputs
            && capabilities.io_binding.outputs
            && required_sync.is_none_or(|sync| capabilities.synchronization.contains(&sync))
            && self
                .input_bindings
                .iter()
                .chain(&self.output_bindings)
                .all(|binding| binding.compatible_with(capabilities).is_ok());
        if !interop_ok {
            return self.reject_or_fallback(
                capabilities,
                "memory, binding, synchronization, or tensor capability is missing",
            );
        }
        if self.input_bindings.is_empty() || self.output_bindings.is_empty() {
            return Err(ZeroCopyError::EmptyBindings);
        }
        if let Err(error) = self
            .input_bindings
            .iter()
            .chain(&self.output_bindings)
            .try_for_each(|binding| binding.validate_interop_evidence(self.device, capabilities))
        {
            if self.strictness == ZeroCopyStrictness::Preferred
                && matches!(&error, ZeroCopyError::MissingLease { .. })
            {
                return self.reject_or_fallback(capabilities, "binding lease is missing");
            }
            return Err(error);
        }
        Ok(ZeroCopyPlan {
            actual: InferencePlacement::DeviceInterop,
            fallback: false,
            access: MemoryAccess::ReadWrite,
            key: self.cache_key(),
        })
    }

    fn reject_or_fallback(
        &self,
        capabilities: &ExternalProviderCapabilities,
        reason: &str,
    ) -> Result<ZeroCopyPlan, ZeroCopyError> {
        if self.strictness == ZeroCopyStrictness::Preferred {
            return Ok(ZeroCopyPlan {
                actual: InferencePlacement::HostStaging,
                fallback: true,
                access: MemoryAccess::ReadWrite,
                key: self.cache_key(),
            });
        }
        Err(ZeroCopyError::CapabilityMissing {
            provider: capabilities.provider,
            reason: reason.into(),
        })
    }

    /// Validates that discovered capabilities refer to the requested device.
    ///
    /// This consumes the capability value but does not retain it; pass capabilities to
    /// [`Self::negotiate`] when resolving the request.
    pub fn with_capabilities(
        self,
        capabilities: ExternalProviderCapabilities,
    ) -> Result<Self, ZeroCopyError> {
        if self.device != capabilities.device {
            return Err(ZeroCopyError::DeviceMismatch {
                requested: Box::new(self.device),
                available: Box::new(capabilities.device),
            });
        }
        Ok(self)
    }

    /// Clones the request with a required provider selection.
    pub fn with_provider(&self, provider: ProviderKind) -> Self {
        let mut request = self.clone();
        request.provider = ProviderPolicy::required(provider);
        request
    }
    /// Clones the request with a synchronization requirement for a required provider.
    ///
    /// Preferred and automatic provider policies are left unchanged.
    pub fn with_sync_mechanism(&self, mechanism: SyncMechanism) -> Self {
        let mut request = self.clone();
        request.provider = match request.provider {
            ProviderPolicy::Required(provider)
            | ProviderPolicy::RequiredWithSync { provider, .. } => {
                ProviderPolicy::RequiredWithSync {
                    provider,
                    sync: mechanism,
                }
            }
            other => other,
        };
        request
    }

    /// Computes a key from the request and its binding evidence.
    ///
    /// This uses Rust's default hasher and is not a persistent or cryptographic identifier.
    pub fn cache_key(&self) -> [u8; 32] {
        let mut output = [0_u8; 32];
        for index in 0..4 {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            self.hash(&mut hasher);
            index.hash(&mut hasher);
            output[index * 8..index * 8 + 8].copy_from_slice(&hasher.finish().to_le_bytes());
        }
        output
    }
}

fn requested_provider(policy: &ProviderPolicy) -> Option<ProviderKind> {
    match policy {
        ProviderPolicy::Required(provider) | ProviderPolicy::RequiredWithSync { provider, .. } => {
            Some(*provider)
        }
        ProviderPolicy::Preferred(providers) => providers.first().copied(),
        ProviderPolicy::Auto => None,
    }
}
fn requested_sync(policy: &ProviderPolicy) -> Option<SyncMechanism> {
    match policy {
        ProviderPolicy::RequiredWithSync { sync, .. } => Some(*sync),
        _ => None,
    }
}

/// Opaque identity of one provider-visible allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExternalAllocationId(pub u64);

impl ExternalAllocationId {
    const fn is_valid(self) -> bool {
        self.0 != 0
    }
}

/// Component responsible for releasing an external allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryOwner {
    /// The Fluxen runtime owns the allocation.
    MotionForge,
    /// The external provider owns the allocation.
    Provider,
    /// The allocation is shared according to the host integration contract.
    Shared,
}

/// Access permitted during an external invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryAccess {
    /// The binding permits reads.
    Read,
    /// The binding permits writes.
    Write,
    /// The binding permits both reads and writes.
    ReadWrite,
}

/// Producer of a synchronization token.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SyncProducer {
    /// Completion was recorded by the graph backend.
    Backend,
    /// Completion was recorded by the external provider.
    Provider,
}

/// Opaque completion point shared between a backend and an external provider.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SynchronizationToken {
    producer: SyncProducer,
    device: DeviceIdentity,
    generation: u64,
    mechanism: SyncMechanism,
}

impl SynchronizationToken {
    /// Describes a completion point without waiting for or validating the underlying primitive.
    pub const fn new(
        producer: SyncProducer,
        device: DeviceIdentity,
        generation: u64,
        mechanism: SyncMechanism,
    ) -> Self {
        Self {
            producer,
            device,
            generation,
            mechanism,
        }
    }
    /// Returns the component that produced the completion point.
    pub const fn producer(&self) -> SyncProducer {
        self.producer
    }
    /// Returns the device associated with the completion point.
    pub const fn device(&self) -> DeviceIdentity {
        self.device
    }
    /// Returns the generation supplied by the producer.
    pub const fn generation(&self) -> u64 {
        self.generation
    }
    /// Returns the synchronization mechanism identified by the token.
    pub const fn mechanism(&self) -> SyncMechanism {
        self.mechanism
    }
}

/// Typed binding declaration for provider I/O binding.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct IoBindingPlan {
    model_port: String,
    tensor: TensorId,
    descriptor: TensorDescriptor,
    allocation: ExternalAllocationId,
    access: MemoryAccess,
    lease: Option<ExternalMemoryLease>,
}

impl IoBindingPlan {
    /// Declares a model port backed by an identified external allocation.
    ///
    /// The port must be nonempty, the allocation identity nonzero, and the descriptor must
    /// describe aligned, contiguous F32 NHWC shared external memory. Attach a live lease before
    /// requesting device interop.
    pub fn new(
        name: impl Into<String>,
        tensor: TensorId,
        descriptor: TensorDescriptor,
        allocation: ExternalAllocationId,
        access: MemoryAccess,
    ) -> Result<Self, ZeroCopyError> {
        let name = name.into();
        if name.is_empty() {
            return Err(ZeroCopyError::TensorDescriptorMismatch {
                name,
                reason: "model port must not be empty".into(),
            });
        }
        if !allocation.is_valid() {
            return Err(ZeroCopyError::MissingAllocationIdentity { name });
        }
        validate_interop_descriptor(&name, &descriptor)?;
        Ok(Self {
            model_port: name,
            tensor,
            descriptor,
            allocation,
            access,
            lease: None,
        })
    }

    /// Attaches the live allocation lease required for device interop.
    pub fn with_lease(mut self, lease: ExternalMemoryLease) -> Result<Self, ZeroCopyError> {
        if lease.allocation != self.allocation {
            return Err(ZeroCopyError::AllocationMismatch {
                expected: self.allocation,
                actual: lease.allocation,
            });
        }
        if !lease.live {
            return Err(ZeroCopyError::InvalidLifetime {
                reason: "binding lease is already retired".into(),
            });
        }
        self.lease = Some(lease);
        Ok(self)
    }
    /// Creates a write binding for another port using the same tensor, allocation, and lease.
    pub fn output(&self, name: impl Into<String>) -> Result<Self, ZeroCopyError> {
        let mut output = Self::new(
            name,
            self.tensor,
            self.descriptor.clone(),
            self.allocation,
            MemoryAccess::Write,
        )?;
        output.lease = self.lease.clone();
        Ok(output)
    }
    /// Validates that the supplied token was produced by the provider.
    ///
    /// This method does not retain the token or wait for synchronization.
    pub fn bind_after(self, token: SynchronizationToken) -> Result<Self, ZeroCopyError> {
        if token.producer != SyncProducer::Provider {
            return Err(ZeroCopyError::SynchronizationPending {
                generation: token.generation,
            });
        }
        Ok(self)
    }
    /// Returns the external allocation identified by this binding.
    pub fn allocation(&self) -> ExternalAllocationId {
        self.allocation
    }
    /// Returns the graph tensor associated with the model port.
    pub fn tensor(&self) -> TensorId {
        self.tensor
    }
    /// Returns the declared tensor descriptor.
    pub fn descriptor(&self) -> &TensorDescriptor {
        &self.descriptor
    }
    /// Returns the model's named input or output port.
    pub fn model_port(&self) -> &str {
        &self.model_port
    }
    /// Returns the binding's declared access mode.
    pub fn access(&self) -> MemoryAccess {
        self.access
    }

    /// Returns the lifetime evidence attached to this binding, if any.
    pub fn lease(&self) -> Option<&ExternalMemoryLease> {
        self.lease.as_ref()
    }

    fn validate_interop_evidence(
        &self,
        device: DeviceIdentity,
        capabilities: &ExternalProviderCapabilities,
    ) -> Result<(), ZeroCopyError> {
        let lease = self
            .lease
            .as_ref()
            .ok_or_else(|| ZeroCopyError::MissingLease {
                name: self.model_port.clone(),
            })?;
        if !self.allocation.is_valid() {
            return Err(ZeroCopyError::MissingAllocationIdentity {
                name: self.model_port.clone(),
            });
        }
        if lease.allocation != self.allocation {
            return Err(ZeroCopyError::AllocationMismatch {
                expected: self.allocation,
                actual: lease.allocation,
            });
        }
        if !lease.live {
            return Err(ZeroCopyError::InvalidLifetime {
                reason: "binding lease is already retired".into(),
            });
        }
        if lease.device != device || lease.ready.device != device {
            return Err(ZeroCopyError::DeviceMismatch {
                requested: Box::new(device),
                available: Box::new(lease.device),
            });
        }
        if lease.ready.producer != SyncProducer::Backend {
            return Err(ZeroCopyError::SynchronizationPending {
                generation: lease.ready.generation,
            });
        }
        if !capabilities
            .synchronization
            .contains(&lease.ready.mechanism)
        {
            return Err(ZeroCopyError::CapabilityMissing {
                provider: capabilities.provider,
                reason: "provider/backend synchronization is not supported".into(),
            });
        }
        Ok(())
    }
    fn compatible_with(
        &self,
        capabilities: &ExternalProviderCapabilities,
    ) -> Result<(), ZeroCopyError> {
        if !capabilities
            .tensors
            .scalar_types
            .contains(&self.descriptor.scalar)
            || !capabilities
                .tensors
                .layouts
                .contains(&self.descriptor.layout)
            || (!capabilities.tensors.supports_strides && !is_contiguous(&self.descriptor))
        {
            return Err(ZeroCopyError::TensorDescriptorMismatch {
                name: self.model_port.clone(),
                reason: "tensor descriptor is not supported".into(),
            });
        }
        Ok(())
    }
}

fn is_contiguous(descriptor: &TensorDescriptor) -> bool {
    let crate::TensorShape::Static(shape) = &descriptor.shape else {
        return false;
    };
    if descriptor.strides.len() != shape.len() {
        return false;
    }
    let mut expected = descriptor.scalar.byte_size();
    for (stride, dimension) in descriptor.strides.iter().zip(shape.iter()).rev() {
        if *stride != expected {
            return false;
        }
        expected = match expected.checked_mul(*dimension) {
            Some(value) => value,
            None => return false,
        };
    }
    true
}

fn validate_interop_descriptor(
    name: &str,
    descriptor: &TensorDescriptor,
) -> Result<(), ZeroCopyError> {
    let TensorMemory::SharedExternal = descriptor.memory else {
        return Err(ZeroCopyError::TensorDescriptorMismatch {
            name: name.into(),
            reason: "zero-copy bindings require shared external memory".into(),
        });
    };
    if descriptor.scalar != ScalarType::F32
        || descriptor.layout != TensorLayout::NHWC
        || !is_contiguous(descriptor)
        || descriptor.alignment < 4
        || !descriptor.alignment.is_power_of_two()
    {
        return Err(ZeroCopyError::TensorDescriptorMismatch {
            name: name.into(),
            reason: "expected contiguous aligned F32 NHWC tensor".into(),
        });
    }
    Ok(())
}

/// A provider-visible allocation retained until completion.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ExternalMemoryLease {
    allocation: ExternalAllocationId,
    owner: MemoryOwner,
    device: DeviceIdentity,
    access: MemoryAccess,
    ready: SynchronizationToken,
    completed: Option<SynchronizationToken>,
    live: bool,
}

impl ExternalMemoryLease {
    /// Creates a live lease whose readiness token comes from the same-device backend.
    ///
    /// A nonzero allocation identity and a backend-produced readiness token are required.
    /// Creating the lease records evidence; it does not acquire or retain a native allocation.
    pub fn new(
        allocation: ExternalAllocationId,
        owner: MemoryOwner,
        device: DeviceIdentity,
        access: MemoryAccess,
        ready: SynchronizationToken,
    ) -> Result<Self, ZeroCopyError> {
        if !allocation.is_valid() {
            return Err(ZeroCopyError::MissingAllocationIdentity {
                name: "external allocation".into(),
            });
        }
        if ready.device != device || ready.producer != SyncProducer::Backend {
            return Err(ZeroCopyError::InvalidLifetime {
                reason: "lease must begin after a backend token on the same device".into(),
            });
        }
        Ok(Self {
            allocation,
            owner,
            device,
            access,
            ready,
            completed: None,
            live: true,
        })
    }
    /// Records provider completion on the same device at or after the readiness generation.
    ///
    /// This records the supplied token and does not wait on its underlying primitive.
    pub fn complete(&mut self, token: SynchronizationToken) -> Result<(), ZeroCopyError> {
        if token.device != self.device {
            return Err(ZeroCopyError::DeviceMismatch {
                requested: Box::new(self.device),
                available: Box::new(token.device),
            });
        }
        if token.producer != SyncProducer::Provider || token.generation < self.ready.generation {
            return Err(ZeroCopyError::InvalidLifetime {
                reason: "provider completion is stale or has the wrong producer".into(),
            });
        }
        self.completed = Some(token);
        Ok(())
    }
    /// Marks the lease inactive after provider completion has been recorded.
    ///
    /// Returns [`ZeroCopyError::CompletionPending`] if no completion token is present.
    pub fn retire(&mut self) -> Result<(), ZeroCopyError> {
        if self.completed.is_none() {
            return Err(ZeroCopyError::CompletionPending {
                allocation: self.allocation,
            });
        }
        self.live = false;
        Ok(())
    }
    /// Returns whether this lease has not been retired.
    pub const fn is_live(&self) -> bool {
        self.live
    }
    /// Returns the identified external allocation.
    pub const fn allocation(&self) -> ExternalAllocationId {
        self.allocation
    }
    /// Returns the declared allocation owner.
    pub const fn owner(&self) -> MemoryOwner {
        self.owner
    }
    /// Returns the declared allocation access mode.
    pub const fn access(&self) -> MemoryAccess {
        self.access
    }
    /// Returns the backend-produced readiness token.
    pub const fn ready(&self) -> SynchronizationToken {
        self.ready
    }
    /// Returns the device identity associated with the lease.
    pub const fn device(&self) -> DeviceIdentity {
        self.device
    }
    /// Returns the recorded provider completion token, if one was supplied.
    pub const fn completion(&self) -> Option<SynchronizationToken> {
        self.completed
    }
}

/// A resolved binding retains its allocation identity for execution reporting.
pub type ResolvedIoBinding = IoBindingPlan;

/// Declared placement and implied host-copy counts for one external invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZeroCopyExecutionReport {
    provider: ProviderKind,
    placement: InferencePlacement,
    input_copies: usize,
    output_copies: usize,
    bindings: Vec<ResolvedIoBinding>,
}

impl ZeroCopyExecutionReport {
    /// Constructs a placement report and derives host-copy counts from the binding access modes.
    ///
    /// Device interop requires nonempty bindings with matching live allocation leases and backend
    /// readiness tokens. Counts describe the declared placement, not measured transfer traffic.
    pub fn from_bindings(
        provider: ProviderKind,
        placement: InferencePlacement,
        bindings: Vec<ResolvedIoBinding>,
    ) -> Result<Self, ZeroCopyError> {
        if placement == InferencePlacement::DeviceInterop {
            if bindings.is_empty() {
                return Err(ZeroCopyError::EmptyBindings);
            }
            bindings.iter().try_for_each(|binding| {
                if !binding.allocation.is_valid() {
                    return Err(ZeroCopyError::MissingAllocationIdentity {
                        name: binding.model_port.clone(),
                    });
                }
                let lease = binding
                    .lease
                    .as_ref()
                    .ok_or_else(|| ZeroCopyError::MissingLease {
                        name: binding.model_port.clone(),
                    })?;
                if !lease.live {
                    return Err(ZeroCopyError::InvalidLifetime {
                        reason: "binding lease is already retired".into(),
                    });
                }
                if lease.allocation != binding.allocation {
                    return Err(ZeroCopyError::AllocationMismatch {
                        expected: binding.allocation,
                        actual: lease.allocation,
                    });
                }
                if lease.ready.producer != SyncProducer::Backend {
                    return Err(ZeroCopyError::SynchronizationPending {
                        generation: lease.ready.generation,
                    });
                }
                Ok(())
            })?;
        }
        let input_copies = usize::from(placement == InferencePlacement::HostStaging)
            * bindings
                .iter()
                .filter(|binding| {
                    matches!(binding.access, MemoryAccess::Read | MemoryAccess::ReadWrite)
                })
                .count();
        let output_copies = usize::from(placement == InferencePlacement::HostStaging)
            * bindings
                .iter()
                .filter(|binding| {
                    matches!(
                        binding.access,
                        MemoryAccess::Write | MemoryAccess::ReadWrite
                    )
                })
                .count();
        Ok(Self {
            provider,
            placement,
            input_copies,
            output_copies,
            bindings,
        })
    }
    /// Returns the provider associated with this invocation.
    pub const fn provider(&self) -> ProviderKind {
        self.provider
    }
    /// Returns the declared execution placement.
    pub const fn placement(&self) -> InferencePlacement {
        self.placement
    }
    /// Returns the number of host-staged input bindings implied by the placement.
    pub const fn input_copies(&self) -> usize {
        self.input_copies
    }
    /// Returns the number of host-staged output bindings implied by the placement.
    pub const fn output_copies(&self) -> usize {
        self.output_copies
    }
    /// Returns the sum of the declared input and output host-copy counts.
    pub const fn host_copy_count(&self) -> usize {
        self.input_copies + self.output_copies
    }
    /// Returns the resolved bindings used to construct this report.
    pub fn bindings(&self) -> &[ResolvedIoBinding] {
        &self.bindings
    }
}
