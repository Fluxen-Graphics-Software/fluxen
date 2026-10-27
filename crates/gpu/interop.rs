//! Backend-neutral contracts for external device-memory interoperability.

use std::{
    error::Error,
    fmt,
    hash::{Hash, Hasher},
};

use motionforge_core::{ScalarType, TensorLayout};

use crate::{
    InferencePlacement, ProviderKind, ProviderPolicy, TensorDescriptor, TensorId, TensorMemory,
};

/// API family used to derive an opaque device identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BackendApi {
    Wgpu,
    DawnWebGpu,
    Metal,
    Cuda,
    Cpu,
}

/// Opaque identity of the adapter, device, and driver participating in interop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceIdentity {
    pub api: BackendApi,
    pub adapter: [u8; 32],
    pub device: [u8; 32],
    pub driver: [u8; 32],
}

/// Allocation domain that a provider can import or export.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExternalMemoryKind {
    Host,
    BackendStaging,
    WgpuBuffer,
    DawnBuffer,
    MetalBuffer,
    CudaBuffer,
}

/// Cross-component completion primitive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SyncMechanism {
    HostWait,
    Timeline,
    SharedEvent,
    CudaEvent,
    ProviderManaged,
}

/// Capabilities of provider input/output binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IoBindingCapabilities {
    pub inputs: bool,
    pub outputs: bool,
    pub aliases: bool,
}

/// Tensor properties accepted by an external provider.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorInteropCapabilities {
    pub scalar_types: Vec<ScalarType>,
    pub layouts: Vec<TensorLayout>,
    pub supports_strides: bool,
}

/// Runtime capabilities discovered by a concrete provider adapter.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ExternalProviderCapabilities {
    pub provider: ProviderKind,
    pub device: DeviceIdentity,
    pub memory: Vec<ExternalMemoryKind>,
    pub synchronization: Vec<SyncMechanism>,
    pub io_binding: IoBindingCapabilities,
    pub tensors: TensorInteropCapabilities,
    pub capability_revision: [u8; 32],
}

/// Whether interop is mandatory or may use the host-staged fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ZeroCopyStrictness {
    Required,
    Preferred,
}

/// Typed failures for interop negotiation and lifetime validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ZeroCopyError {
    EmptyBindings,
    MissingAllocationIdentity {
        name: String,
    },
    MissingLease {
        name: String,
    },
    DeviceMismatch {
        requested: Box<DeviceIdentity>,
        available: Box<DeviceIdentity>,
    },
    CapabilityMissing {
        provider: ProviderKind,
        reason: String,
    },
    TensorDescriptorMismatch {
        name: String,
        reason: String,
    },
    SynchronizationPending {
        generation: u64,
    },
    CompletionPending {
        allocation: ExternalAllocationId,
    },
    ProviderCompletionMissing {
        allocation: ExternalAllocationId,
    },
    InvalidLifetime {
        reason: String,
    },
    AllocationMismatch {
        expected: ExternalAllocationId,
        actual: ExternalAllocationId,
    },
    AliasingUnsupported {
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
    pub const fn actual_placement(&self) -> InferencePlacement {
        self.actual
    }
    pub const fn memory_access(&self) -> MemoryAccess {
        self.access
    }
    pub const fn fell_back(&self) -> bool {
        self.fallback
    }
    pub const fn cache_key(&self) -> [u8; 32] {
        self.key
    }
}

/// Negotiates an external provider's device-memory path.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ZeroCopyRequest {
    pub provider: ProviderPolicy,
    pub device: DeviceIdentity,
    pub strictness: ZeroCopyStrictness,
    pub input_bindings: Vec<IoBindingPlan>,
    pub output_bindings: Vec<IoBindingPlan>,
}

impl ZeroCopyRequest {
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

    pub fn with_provider(&self, provider: ProviderKind) -> Self {
        let mut request = self.clone();
        request.provider = ProviderPolicy::required(provider);
        request
    }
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
    MotionForge,
    Provider,
    Shared,
}

/// Access permitted during an external invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryAccess {
    Read,
    Write,
    ReadWrite,
}

/// Producer of a synchronization token.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SyncProducer {
    Backend,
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
    pub const fn producer(&self) -> SyncProducer {
        self.producer
    }
    pub const fn device(&self) -> DeviceIdentity {
        self.device
    }
    pub const fn generation(&self) -> u64 {
        self.generation
    }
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
    pub fn bind_after(self, token: SynchronizationToken) -> Result<Self, ZeroCopyError> {
        if token.producer != SyncProducer::Provider {
            return Err(ZeroCopyError::SynchronizationPending {
                generation: token.generation,
            });
        }
        Ok(self)
    }
    pub fn allocation(&self) -> ExternalAllocationId {
        self.allocation
    }
    pub fn tensor(&self) -> TensorId {
        self.tensor
    }
    pub fn descriptor(&self) -> &TensorDescriptor {
        &self.descriptor
    }
    pub fn model_port(&self) -> &str {
        &self.model_port
    }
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
    pub fn retire(&mut self) -> Result<(), ZeroCopyError> {
        if self.completed.is_none() {
            return Err(ZeroCopyError::CompletionPending {
                allocation: self.allocation,
            });
        }
        self.live = false;
        Ok(())
    }
    pub const fn is_live(&self) -> bool {
        self.live
    }
    pub const fn allocation(&self) -> ExternalAllocationId {
        self.allocation
    }
    pub const fn owner(&self) -> MemoryOwner {
        self.owner
    }
    pub const fn access(&self) -> MemoryAccess {
        self.access
    }
    pub const fn ready(&self) -> SynchronizationToken {
        self.ready
    }
    pub const fn device(&self) -> DeviceIdentity {
        self.device
    }
    pub const fn completion(&self) -> Option<SynchronizationToken> {
        self.completed
    }
}

/// A resolved binding retains its allocation identity for execution reporting.
pub type ResolvedIoBinding = IoBindingPlan;

/// Measured placement and copy behavior for one external invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZeroCopyExecutionReport {
    provider: ProviderKind,
    placement: InferencePlacement,
    input_copies: usize,
    output_copies: usize,
    bindings: Vec<ResolvedIoBinding>,
}

impl ZeroCopyExecutionReport {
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
    pub const fn provider(&self) -> ProviderKind {
        self.provider
    }
    pub const fn placement(&self) -> InferencePlacement {
        self.placement
    }
    pub const fn input_copies(&self) -> usize {
        self.input_copies
    }
    pub const fn output_copies(&self) -> usize {
        self.output_copies
    }
    pub const fn host_copy_count(&self) -> usize {
        self.input_copies + self.output_copies
    }
    pub fn bindings(&self) -> &[ResolvedIoBinding] {
        &self.bindings
    }
}
