//! Backend-neutral render graph and execution contracts for MotionForge.
//!
//! This crate contains no concrete GPU API. Backend implementations own physical resources and
//! interpret the immutable plans produced here.

use std::{
    collections::{BTreeSet, HashMap, HashSet},
    error::Error,
    fmt,
    hash::{Hash, Hasher},
};

mod interop;
pub mod trace;

pub use interop::*;
pub use trace::TraceExternalExecutor;
pub use trace::{TraceBackend, TraceEncoder, TraceError, TraceEvent, TraceSubmission};

/// A configured operation that can validate and attach itself to a render graph.
///
/// This protocol is intentionally separate from the stateful unary [`EffectNode`] contract. It
/// is suitable for graph operations with named inputs and multiple outputs, including external
/// inference. A failed attachment must leave the graph observably unchanged.
pub trait GraphNode {
    /// Graph-local result returned by a successful attachment.
    type Output;
    /// Typed failure returned by validation or graph construction.
    type Error: Error + Send + Sync + 'static;

    /// Validates and attaches the configured operation to `graph`.
    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error>;
}

pub use motionforge_core::{
    AlphaMode, BufferDesc, BufferRange, BufferRangeError, BufferUsage, ColorMetadata, ColorSpace,
    DescriptorError, Extent, FrameDesc, ImageDesc, PixelFormat, ResourceDimension, Roi, ScalarType,
    TensorLayout, TextureDesc, TextureUsage, TileGrid, TileGridError, TileWindow, Timestamp,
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

/// A graph-local identifier for a logical texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureId(u32);

impl TextureId {
    /// Returns the stable numeric value of this graph-local identifier.
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// A graph-local identifier for a logical byte-addressable buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferId(u32);

impl BufferId {
    /// Returns the stable numeric value of this graph-local identifier.
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// A graph-local identifier for a logical tensor used by an external operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TensorId(u32);

impl TensorId {
    /// Returns the stable numeric value of this graph-local identifier.
    pub const fn index(self) -> u32 {
        self.0
    }

    /// Creates a graph-local identifier for contract tests and adapter registries.
    pub const fn from_raw(value: u32) -> Self {
        Self(value)
    }
}

/// Owned bytes returned by a host-staged external operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostTensorPayload {
    tensor: TensorId,
    descriptor: TensorDescriptor,
    bytes: Vec<u8>,
}

impl HostTensorPayload {
    /// Creates a validated payload for a graph-owned tensor.
    pub fn new(
        tensor: TensorId,
        descriptor: TensorDescriptor,
        bytes: Vec<u8>,
    ) -> Result<Self, HostTensorPayloadError> {
        let expected = descriptor
            .byte_len()
            .map_err(HostTensorPayloadError::InvalidDescriptor)?;
        if !matches!(
            descriptor.memory,
            TensorMemory::Host | TensorMemory::BackendStaging
        ) {
            return Err(HostTensorPayloadError::UnsupportedMemory {
                memory: descriptor.memory,
            });
        }
        if bytes.len() != expected {
            return Err(HostTensorPayloadError::ByteLengthMismatch {
                expected,
                actual: bytes.len(),
            });
        }
        Ok(Self {
            tensor,
            descriptor,
            bytes,
        })
    }

    /// Creates a payload using a validated external binding declaration.
    pub fn from_binding(
        binding: &ExternalTensorBinding,
        bytes: Vec<u8>,
    ) -> Result<Self, HostTensorPayloadError> {
        Self::new(binding.tensor, binding.descriptor.clone(), bytes)
    }

    /// Returns the graph-local tensor identifier.
    pub const fn tensor(&self) -> TensorId {
        self.tensor
    }

    /// Returns the declared tensor descriptor.
    pub const fn descriptor(&self) -> &TensorDescriptor {
        &self.descriptor
    }

    /// Returns the packed host bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// Typed validation failures for host-staged tensor payloads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostTensorPayloadError {
    /// The descriptor is not supported by the current graph lowering.
    InvalidDescriptor(TensorDescriptorError),
    /// The payload requested a provider-owned or shared allocation.
    UnsupportedMemory { memory: TensorMemory },
    /// The byte payload does not match the descriptor.
    ByteLengthMismatch { expected: usize, actual: usize },
}

impl fmt::Display for HostTensorPayloadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDescriptor(error) => {
                write!(formatter, "invalid host tensor descriptor: {error}")
            }
            Self::UnsupportedMemory { memory } => {
                write!(formatter, "tensor memory {memory:?} is not host-staged")
            }
            Self::ByteLengthMismatch { expected, actual } => {
                write!(
                    formatter,
                    "host tensor payload has {actual} bytes, expected {expected}"
                )
            }
        }
    }
}

impl Error for HostTensorPayloadError {}

/// One dimension of a tensor shape that may be fixed or resolved by a later graph phase.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum TensorDimension {
    /// A fixed, non-zero dimension.
    Known(usize),
    /// A named dimension resolved by a future dynamic-shape lowering.
    Symbol(String),
}

/// Tensor shape declared to the graph.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum TensorShape {
    /// A fully static shape supported by the G0 contract.
    Static(Vec<usize>),
    /// A symbolic shape reserved for a later dynamic-shape lowering.
    Symbolic(Vec<TensorDimension>),
}

/// Ownership domain requested for a tensor allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TensorMemory {
    /// Caller-owned host memory passed to an external operation.
    Host,
    /// Backend-owned host-visible staging memory.
    BackendStaging,
    /// Provider-owned device memory reserved for a later interop lowering.
    ProviderDevice,
    /// A backend/provider shared allocation reserved for a later interop lowering.
    SharedExternal,
}

/// A statically shaped tensor declaration for an external graph operation.
///
/// G0 accepts only contiguous `F32` tensors in [`TensorMemory::Host`] or
/// [`TensorMemory::BackendStaging`]. Symbolic shapes and device-memory domains are represented
/// here so later lowerings can extend the contract without changing the resource vocabulary, but
/// they are rejected by [`Self::validate`] until that lowering exists.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorDescriptor {
    /// Scalar storage type.
    pub scalar: ScalarType,
    /// Tensor dimensions in storage order.
    pub shape: TensorShape,
    /// Semantic tensor layout.
    pub layout: TensorLayout,
    /// Byte strides in storage order.
    pub strides: Vec<usize>,
    /// Required byte alignment of the first tensor element.
    pub alignment: usize,
    /// Requested allocation domain.
    pub memory: TensorMemory,
}

impl TensorDescriptor {
    /// Validates the subset of tensor descriptors implemented by the G0 graph contract.
    pub fn validate(&self) -> Result<(), TensorDescriptorError> {
        if self.scalar != ScalarType::F32 {
            return Err(TensorDescriptorError::UnsupportedScalar {
                scalar: self.scalar,
            });
        }
        let TensorShape::Static(shape) = &self.shape else {
            return Err(TensorDescriptorError::SymbolicShapeUnsupported);
        };
        if shape.is_empty() {
            return Err(TensorDescriptorError::EmptyShape);
        }
        if shape.contains(&0) {
            return Err(TensorDescriptorError::ZeroDimension);
        }
        let expected_rank = match self.layout {
            TensorLayout::C => 1,
            TensorLayout::CHW | TensorLayout::HWC => 3,
            TensorLayout::NCHW | TensorLayout::NHWC => 4,
            TensorLayout::Strided(_) => {
                return Err(TensorDescriptorError::UnsupportedLayout {
                    layout: self.layout.clone(),
                });
            }
        };
        if shape.len() != expected_rank {
            return Err(TensorDescriptorError::LayoutRankMismatch {
                layout: self.layout.clone(),
                expected: expected_rank,
                actual: shape.len(),
            });
        }
        if self.alignment < self.scalar.byte_size() || !self.alignment.is_power_of_two() {
            return Err(TensorDescriptorError::InvalidAlignment {
                alignment: self.alignment,
            });
        }
        if !matches!(
            self.memory,
            TensorMemory::Host | TensorMemory::BackendStaging
        ) {
            return Err(TensorDescriptorError::UnsupportedMemory {
                memory: self.memory,
            });
        }
        let expected = contiguous_tensor_strides(shape, self.scalar.byte_size())?;
        if self.strides != expected {
            return Err(TensorDescriptorError::NonContiguousStrides {
                expected,
                actual: self.strides.clone(),
            });
        }
        Ok(())
    }

    /// Returns the packed byte length after validating the static G0 descriptor contract.
    pub fn byte_len(&self) -> Result<usize, TensorDescriptorError> {
        self.validate()?;
        let TensorShape::Static(shape) = &self.shape else {
            return Err(TensorDescriptorError::SymbolicShapeUnsupported);
        };
        shape
            .iter()
            .try_fold(self.scalar.byte_size(), |bytes, dimension| {
                bytes
                    .checked_mul(*dimension)
                    .ok_or(TensorDescriptorError::SizeOverflow)
            })
    }
}

fn contiguous_tensor_strides(
    shape: &[usize],
    scalar_size: usize,
) -> Result<Vec<usize>, TensorDescriptorError> {
    let mut strides = vec![0; shape.len()];
    let mut stride = scalar_size;
    for (index, dimension) in shape.iter().enumerate().rev() {
        strides[index] = stride;
        stride = stride
            .checked_mul(*dimension)
            .ok_or(TensorDescriptorError::SizeOverflow)?;
    }
    Ok(strides)
}

/// Errors returned while validating a neutral tensor descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TensorDescriptorError {
    /// A G0 tensor must contain at least one dimension.
    EmptyShape,
    /// A G0 tensor dimension must be non-zero.
    ZeroDimension,
    /// G0 supports only `F32` tensors.
    UnsupportedScalar { scalar: ScalarType },
    /// G0 does not lower the selected layout.
    UnsupportedLayout { layout: TensorLayout },
    /// The semantic layout and number of dimensions disagree.
    LayoutRankMismatch {
        /// Layout declared by the tensor.
        layout: TensorLayout,
        /// Required number of dimensions.
        expected: usize,
        /// Declared number of dimensions.
        actual: usize,
    },
    /// The descriptor has no supported static shape yet.
    SymbolicShapeUnsupported,
    /// The declared first-element alignment is invalid.
    InvalidAlignment { alignment: usize },
    /// The requested memory domain has no G0 lowering.
    UnsupportedMemory { memory: TensorMemory },
    /// Tensor strides are not packed and contiguous.
    NonContiguousStrides {
        /// Required packed byte strides.
        expected: Vec<usize>,
        /// Declared byte strides.
        actual: Vec<usize>,
    },
    /// Tensor byte-size arithmetic overflowed the host address space.
    SizeOverflow,
}

impl fmt::Display for TensorDescriptorError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyShape => formatter.write_str("tensor shape must not be empty"),
            Self::ZeroDimension => formatter.write_str("tensor dimensions must be non-zero"),
            Self::UnsupportedScalar { scalar } => {
                write!(formatter, "tensor scalar {scalar:?} is not supported by G0")
            }
            Self::UnsupportedLayout { layout } => {
                write!(formatter, "tensor layout {layout:?} is not supported by G0")
            }
            Self::LayoutRankMismatch {
                layout,
                expected,
                actual,
            } => write!(
                formatter,
                "tensor layout {layout:?} requires rank {expected}, received rank {actual}"
            ),
            Self::SymbolicShapeUnsupported => {
                formatter.write_str("symbolic tensor shapes are not supported by G0")
            }
            Self::InvalidAlignment { alignment } => {
                write!(
                    formatter,
                    "tensor alignment {alignment} is not a supported power of two"
                )
            }
            Self::UnsupportedMemory { memory } => {
                write!(
                    formatter,
                    "tensor memory domain {memory:?} is not supported by G0"
                )
            }
            Self::NonContiguousStrides { expected, actual } => write!(
                formatter,
                "tensor strides {actual:?} are not contiguous; expected {expected:?}"
            ),
            Self::SizeOverflow => formatter.write_str("tensor byte length overflows usize"),
        }
    }
}

impl Error for TensorDescriptorError {}

/// A graph-local identifier for a logical pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PassId(u32);

impl PassId {
    /// Returns the stable numeric value of this graph-local identifier.
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// A stable identifier for a shader known to a backend.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ShaderId(String);

impl ShaderId {
    /// Creates a logical shader identifier.
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// Returns the logical shader identifier.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Access requested by a pass for a logical texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Access {
    /// The pass reads the resource without modifying it.
    Read,
    /// The pass writes the resource without relying on its previous contents.
    Write,
    /// The pass reads and modifies the resource.
    ReadWrite,
}

/// A backend-neutral compute pass declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputePass {
    /// Human-readable label for diagnostics.
    pub label: String,
    /// Shader entry identity.
    pub shader: ShaderId,
    /// Textures read by the pass.
    pub reads: Vec<TextureId>,
    /// Textures written by the pass.
    pub writes: Vec<TextureId>,
    /// Number of workgroups to dispatch.
    pub workgroups: [u32; 3],
    /// Backend-neutral uniform or push-constant payload for the pass.
    pub parameters: Vec<u8>,
}

/// A compute pass that combines sampled/storage textures with storage buffers.
///
/// Bindings use a stable ABI: input texture at slot 0, output texture at slot 1, storage
/// buffers starting at slot 2, and the optional uniform payload after the buffers. This keeps
/// mixed texture/statistics pipelines backend-neutral while allowing backends to specialize the
/// physical bind-group layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MixedComputePass {
    /// Human-readable label for diagnostics.
    pub label: String,
    /// Shader entry identity.
    pub shader: ShaderId,
    /// Textures read by the pass; the first is binding 0.
    pub reads: Vec<TextureId>,
    /// Textures written by the pass; the first is binding 1.
    pub writes: Vec<TextureId>,
    /// Storage-buffer bindings after the texture bindings.
    pub buffer_bindings: Vec<BufferBinding>,
    /// Buffers read by the pass.
    pub buffer_reads: Vec<BufferId>,
    /// Buffers written by the pass.
    pub buffer_writes: Vec<BufferId>,
    /// Number of workgroups to dispatch.
    pub workgroups: [u32; 3],
    /// Backend-neutral uniform payload after texture and storage bindings.
    pub parameters: Vec<u8>,
}

/// A storage-buffer binding declared by a buffer compute pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferBinding {
    /// Shader binding slot.
    pub slot: u32,
    /// Logical buffer resource bound at the slot.
    pub buffer: BufferId,
    /// Access mode required by the shader.
    pub access: Access,
    /// Optional subrange bound to the shader.
    pub range: Option<BufferRange>,
}

impl BufferBinding {
    /// Creates a storage-buffer binding with an optional whole-buffer range.
    pub const fn storage(slot: u32, buffer: BufferId, access: Access) -> Self {
        Self {
            slot,
            buffer,
            access,
            range: None,
        }
    }

    /// Restricts this binding to a validated byte range at graph construction time.
    pub const fn with_range(mut self, range: BufferRange) -> Self {
        self.range = Some(range);
        self
    }
}

/// A compute pass whose resources are logical storage buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferComputePass {
    /// Human-readable label for diagnostics.
    pub label: String,
    /// Shader entry identity.
    pub shader: ShaderId,
    /// Buffers read by the pass.
    pub reads: Vec<BufferId>,
    /// Buffers written by the pass.
    pub writes: Vec<BufferId>,
    /// Storage-buffer binding ABI used by the shader.
    pub bindings: Vec<BufferBinding>,
    /// Number of workgroups to dispatch.
    pub workgroups: [u32; 3],
    /// Backend-neutral uniform or push-constant payload for the pass.
    pub parameters: Vec<u8>,
}

/// A neutral operation in a render plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pass {
    /// Uploads tightly packed bytes into a logical texture.
    Upload {
        /// Destination texture.
        texture: TextureId,
        /// Packed source bytes.
        data: Vec<u8>,
    },
    /// Uploads tightly packed bytes into a logical buffer.
    BufferUpload {
        /// Destination buffer.
        buffer: BufferId,
        /// Source bytes.
        data: Vec<u8>,
    },
    /// A compute dispatch.
    Compute(ComputePass),
    /// A compute dispatch combining textures, storage buffers, and uniform parameters.
    MixedCompute(MixedComputePass),
    /// A storage-buffer compute dispatch.
    BufferCompute(BufferComputePass),
    /// A validated external inference boundary lowered by a future segmented executor.
    ExternalInference(ExternalInferencePass),
}

/// A graph-local logical texture declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureResource {
    /// Graph-local resource identifier.
    pub id: TextureId,
    /// Resource descriptor requested by the graph.
    pub desc: TextureDesc,
    /// Whether the resource is supplied by the caller rather than allocated by the graph.
    pub external: bool,
    /// Optional semantic image metadata propagated with the logical resource.
    pub image: Option<ImageDesc>,
}

/// A graph-local logical buffer declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferResource {
    /// Graph-local resource identifier.
    pub id: BufferId,
    /// Resource descriptor requested by the graph.
    pub desc: BufferDesc,
    /// Whether the resource is supplied by the caller rather than allocated by the graph.
    pub external: bool,
}

/// A graph-local tensor declaration used by an external operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorResource {
    /// Graph-local resource identifier assigned by [`RenderGraph`].
    pub id: TensorId,
    /// Human-readable resource name for diagnostics and graph inspection.
    pub label: String,
    /// Tensor contract declared to the graph.
    pub descriptor: TensorDescriptor,
    /// Whether the tensor is supplied by the caller rather than allocated by the graph.
    pub external: bool,
}

impl TensorResource {
    /// Creates an unassigned declaration for [`RenderGraph::create_tensor`] or
    /// [`RenderGraph::import_tensor`].
    pub fn new(label: impl Into<String>, descriptor: TensorDescriptor) -> Self {
        Self {
            id: TensorId(u32::MAX),
            label: label.into(),
            descriptor,
            external: false,
        }
    }
}

/// Stable identity of an external operation implementation.
///
/// The graph treats the hashes as opaque bytes. They are expected to change when a model or its
/// validated input/output signature changes, and therefore participate in the render-plan cache
/// identity.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ExternalOperationIdentity {
    /// Hash of the external operation or model bytes.
    pub model_hash: [u8; 32],
    /// Hash of the validated external input/output signature.
    pub signature_hash: [u8; 32],
    /// Stable ABI label understood by the external operation adapter.
    pub runtime_abi: String,
}

/// A named tensor binding declared by an external operation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ExternalTensorBinding {
    /// External operation input or output name.
    pub name: String,
    /// Logical tensor resource bound under `name`.
    pub tensor: TensorId,
    /// Descriptor expected by the external operation.
    pub descriptor: TensorDescriptor,
}

/// Provider kinds that an external inference adapter may select.
///
/// This is graph vocabulary only. Its presence does not claim that any provider is linked,
/// registered, or executable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProviderKind {
    /// ONNX Runtime CPU execution provider.
    Cpu,
    /// CUDA execution provider.
    Cuda,
    /// TensorRT execution provider.
    TensorRt,
    /// DirectML execution provider.
    DirectMl,
    /// CoreML execution provider.
    CoreMl,
    /// OpenVINO execution provider.
    OpenVino,
    /// WebGPU execution provider.
    WebGpu,
}

/// Explicit selection policy for an external inference provider.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ProviderPolicy {
    /// Require exactly one provider and reject execution if it is unavailable.
    Required(ProviderKind),
    /// Require one provider and one explicit synchronization mechanism.
    RequiredWithSync {
        provider: ProviderKind,
        sync: SyncMechanism,
    },
    /// Try providers in order and report any fallback at execution time.
    Preferred(Vec<ProviderKind>),
    /// Defer provider choice to the external adapter's documented default policy.
    #[default]
    Auto,
}

impl ProviderPolicy {
    /// Creates a policy that requires one provider.
    pub const fn required(provider: ProviderKind) -> Self {
        Self::Required(provider)
    }

    /// Creates an ordered preferred-provider policy.
    pub fn preferred(providers: Vec<ProviderKind>) -> Self {
        Self::Preferred(providers)
    }
}

/// Requested placement of tensors at an external inference boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InferencePlacement {
    /// Use explicit host-side staging around the external operation.
    HostStaging,
    /// Reserve a provider-specific device interop lowering for a later phase.
    DeviceInterop,
}

/// A backend-neutral external inference operation in a render plan.
///
/// G0 stores and validates this declaration but does not execute it. G1 introduces segmented
/// lowering and an external executor boundary.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ExternalInferencePass {
    /// Human-readable label for diagnostics.
    pub label: String,
    /// Stable operation kind such as `onnx.inference`.
    pub operation: String,
    /// Model and signature identity used for cache invalidation.
    pub identity: ExternalOperationIdentity,
    /// Named input tensor bindings.
    pub inputs: Vec<ExternalTensorBinding>,
    /// Named output tensor bindings.
    pub outputs: Vec<ExternalTensorBinding>,
    /// Requested provider selection policy.
    pub provider: ProviderPolicy,
    /// Requested resource placement policy.
    pub placement: InferencePlacement,
}

/// An immutable validated execution plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderPlan {
    textures: Vec<TextureResource>,
    buffers: Vec<BufferResource>,
    tensors: Vec<TensorResource>,
    passes: Vec<Pass>,
    shader_sources: Vec<(ShaderId, String)>,
    history_textures: Vec<TextureId>,
}

/// One contiguous part of a validated render plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutionSegment {
    /// Ordinary backend work represented by the half-open pass range.
    Gpu {
        /// First pass included in the segment.
        start: usize,
        /// One past the last pass included in the segment.
        end: usize,
        /// Label of the first pass, used for diagnostics.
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
    /// Returns all logical textures in declaration order.
    pub fn textures(&self) -> &[TextureResource] {
        &self.textures
    }

    /// Returns all logical buffers in declaration order.
    pub fn buffers(&self) -> &[BufferResource] {
        &self.buffers
    }

    /// Returns all logical tensors in declaration order.
    pub fn tensors(&self) -> &[TensorResource] {
        &self.tensors
    }

    /// Returns one logical tensor by graph-local identifier.
    pub fn tensor(&self, tensor: TensorId) -> Option<&TensorResource> {
        self.tensors
            .get(tensor.0 as usize)
            .filter(|resource| resource.id == tensor)
    }

    /// Returns all passes in execution order.
    pub fn passes(&self) -> &[Pass] {
        &self.passes
    }

    /// Splits the plan at external inference barriers without submitting or mapping anything.
    pub fn segments(&self) -> Vec<ExecutionSegment> {
        let mut segments = Vec::new();
        let mut gpu_start = None;

        for (index, pass) in self.passes.iter().enumerate() {
            if let Pass::ExternalInference(external) = pass {
                if let Some(start) = gpu_start.take() {
                    segments.push(ExecutionSegment::Gpu {
                        start,
                        end: index,
                        label: self.pass_label(start),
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
                end: self.passes.len(),
                label: self.pass_label(start),
            });
        }
        segments
    }

    fn pass_label(&self, index: usize) -> String {
        match &self.passes[index] {
            Pass::Upload { texture, .. } => format!("upload.texture.{}", texture.index()),
            Pass::BufferUpload { buffer, .. } => format!("upload.buffer.{}", buffer.index()),
            Pass::Compute(pass) => pass.label.clone(),
            Pass::MixedCompute(pass) => pass.label.clone(),
            Pass::BufferCompute(pass) => pass.label.clone(),
            Pass::ExternalInference(pass) => pass.label.clone(),
        }
    }

    fn gpu_subplan(&self, start: usize, end: usize) -> Self {
        let mut plan = self.clone();
        plan.passes = self.passes[start..end].to_vec();
        plan
    }

    /// Returns storage-buffer compute passes in plan order.
    pub fn buffer_passes(&self) -> Vec<&BufferComputePass> {
        self.passes
            .iter()
            .filter_map(|pass| match pass {
                Pass::BufferCompute(pass) => Some(pass),
                Pass::Upload { .. } | Pass::BufferUpload { .. } | Pass::Compute(_) => None,
                Pass::MixedCompute(_) | Pass::ExternalInference(_) => None,
            })
            .collect()
    }

    /// Returns the WGSL source registered for a logical shader, if present.
    pub fn shader_source(&self, shader: &ShaderId) -> Option<&str> {
        self.shader_sources
            .iter()
            .find(|(id, _)| id == shader)
            .map(|(_, source)| source.as_str())
    }

    /// Iterates over shader sources embedded in this plan.
    pub fn shader_sources(&self) -> impl Iterator<Item = (&ShaderId, &str)> {
        self.shader_sources
            .iter()
            .map(|(shader, source)| (shader, source.as_str()))
    }

    /// Returns logical resources backed by persistent temporal history bindings.
    pub fn history_textures(&self) -> &[TextureId] {
        &self.history_textures
    }

    /// Takes host upload payloads after execution so a streaming host can reuse their capacity.
    ///
    /// Callers must invoke this only after the backend has encoded the plan. The backend has
    /// already copied upload data into its command queue at that point.
    pub fn take_upload_buffers(&mut self) -> Vec<Vec<u8>> {
        self.passes
            .iter_mut()
            .filter_map(|pass| match pass {
                Pass::Upload { data, .. } if !data.is_empty() => Some(std::mem::take(data)),
                Pass::BufferUpload { data, .. } if !data.is_empty() => Some(std::mem::take(data)),
                Pass::Compute(_)
                | Pass::MixedCompute(_)
                | Pass::BufferCompute(_)
                | Pass::ExternalInference(_) => None,
                Pass::Upload { .. } => None,
                Pass::BufferUpload { .. } => None,
            })
            .collect()
    }

    /// Replaces one upload payload while retaining the validated graph topology.
    ///
    /// The previous payload is returned so streaming hosts can recycle its allocation. The
    /// replacement must have the same packed size as the declared destination texture.
    pub fn replace_upload(
        &mut self,
        texture: TextureId,
        data: Vec<u8>,
    ) -> Result<Vec<u8>, GraphError> {
        let expected = self
            .textures
            .iter()
            .find(|resource| resource.id == texture)
            .ok_or(GraphError::UnknownTexture { texture })?
            .desc
            .byte_size()
            .ok_or(GraphError::UploadTooLarge { texture })?;
        if data.len() != expected {
            return Err(GraphError::UploadLength {
                texture,
                expected,
                actual: data.len(),
            });
        }
        for pass in &mut self.passes {
            if let Pass::Upload {
                texture: upload_texture,
                data: payload,
            } = pass
                && *upload_texture == texture
            {
                return Ok(std::mem::replace(payload, data));
            }
        }
        Err(GraphError::MissingUpload { texture })
    }

    /// Returns whether a logical resource is a persistent history input.
    pub fn is_history_texture(&self, texture: TextureId) -> bool {
        self.history_textures.contains(&texture)
    }

    /// Returns adjacent, conservative candidates for pointwise pass fusion.
    ///
    /// Only built-in pure pointwise shaders are reported. Custom WGSL and passes with auxiliary
    /// sampled resources remain barriers because their side effects and binding semantics are not
    /// known to the neutral optimizer.
    pub fn pointwise_fusion_candidates(&self) -> Vec<FusionCandidate> {
        self.passes
            .windows(2)
            .enumerate()
            .filter_map(|(index, passes)| {
                let (Pass::Compute(first), Pass::Compute(second)) = (&passes[0], &passes[1]) else {
                    return None;
                };
                let first_output = *first.writes.first()?;
                let second_input = *second.reads.first()?;
                if first.writes.len() != 1
                    || second.reads.len() != 1
                    || first_output != second_input
                    || !is_pure_pointwise_shader(first.shader.as_str())
                    || !is_pure_pointwise_shader(second.shader.as_str())
                {
                    return None;
                }
                Some(FusionCandidate {
                    first: PassId(index as u32),
                    second: PassId(index as u32 + 1),
                })
            })
            .collect()
    }

    /// Fuses the typed exposure-then-gamma operation when it is safe to do so.
    ///
    /// This is an executable optimization: the returned plan contains a generated WGSL module,
    /// one dispatch instead of two, and no dependency on the intermediate texture contents.
    /// Unknown shaders and custom WGSL remain barriers by design.
    pub fn fuse_pointwise(&mut self) -> FusionReport {
        let mut fused = 0;
        let mut index = 0;
        while index + 1 < self.passes.len() {
            let candidate = match (&self.passes[index], &self.passes[index + 1]) {
                (Pass::Compute(first), Pass::Compute(second))
                    if first.shader.as_str() == "motionforge.exposure"
                        && second.shader.as_str() == "motionforge.gamma"
                        && first.writes.len() == 1
                        && second.reads.len() == 1
                        && second.reads[0] == first.writes[0]
                        && first.parameters.len() == 16
                        && second.parameters.len() == 16
                        && first.reads.len() == 1
                        && second.writes.len() == 1
                        && first.workgroups == second.workgroups =>
                {
                    Some((first.clone(), second.clone()))
                }
                _ => None,
            };
            let Some((first, second)) = candidate else {
                index += 1;
                continue;
            };

            let shader = ShaderId::new("motionforge.fused.exposure-gamma");
            if !self.shader_sources.iter().any(|(id, _)| id == &shader) {
                self.shader_sources
                    .push((shader.clone(), FUSED_EXPOSURE_GAMMA_WGSL.to_owned()));
            }
            let mut parameters = first.parameters;
            parameters.extend(second.parameters);
            self.passes[index] = Pass::Compute(ComputePass {
                label: format!("{} + {}", first.label, second.label),
                shader,
                reads: first.reads,
                writes: second.writes,
                workgroups: first.workgroups,
                parameters,
            });
            self.passes.remove(index + 1);
            fused += 1;
        }
        FusionReport {
            fused_passes: fused,
        }
    }

    /// Lowers a full-frame plan into the deterministic tile windows selected for one output.
    ///
    /// This method only produces the backend-neutral schedule. A backend may execute it when its
    /// shader declares the tile-coordinate ABI; it must not blindly replay a full-frame shader for
    /// every window because that would overlap writes and change results.
    pub fn lower_tiles(
        &self,
        output: TextureId,
        grid: TileGrid,
        roi: Roi,
    ) -> Result<TileExecutionPlan, TileLoweringError> {
        let resource = self
            .textures
            .iter()
            .find(|resource| resource.id == output)
            .ok_or(TileLoweringError::UnknownTexture { texture: output })?;
        if resource.desc.extent != grid.extent {
            return Err(TileLoweringError::ExtentMismatch {
                expected: resource.desc.extent,
                actual: grid.extent,
            });
        }
        let windows = grid.windows_for_roi(roi).map_err(TileLoweringError::Grid)?;
        Ok(TileExecutionPlan {
            output,
            grid,
            windows,
            pass_count: self.passes.len(),
        })
    }

    /// Removes passes that cannot contribute to the requested logical output.
    ///
    /// The optimizer preserves pass order, resource descriptors, shader sources, and all
    /// dependencies of the selected output. Backends can execute the returned plan without
    /// knowing whether optimization was applied.
    pub fn optimize_for(
        mut self,
        output: TextureId,
    ) -> Result<(Self, OptimizationReport), GraphError> {
        if !self.textures.iter().any(|resource| resource.id == output) {
            return Err(GraphError::UnknownTexture { texture: output });
        }
        let output_resource = self
            .textures
            .iter()
            .find(|resource| resource.id == output)
            .expect("output existence was checked");
        if !output_resource.external
            && !self.passes.iter().any(|pass| match pass {
                Pass::Upload { texture, .. } => *texture == output,
                Pass::Compute(compute) => compute.writes.contains(&output),
                Pass::BufferUpload { .. }
                | Pass::MixedCompute(_)
                | Pass::BufferCompute(_)
                | Pass::ExternalInference(_) => false,
            })
        {
            return Err(GraphError::OutputNotProduced { texture: output });
        }

        let mut live = HashSet::from([output]);
        let mut keep = vec![false; self.passes.len()];
        for (index, pass) in self.passes.iter().enumerate().rev() {
            match pass {
                Pass::Upload { texture, .. } => {
                    if live.contains(texture) {
                        keep[index] = true;
                    }
                }
                Pass::Compute(compute) => {
                    if compute.writes.iter().any(|texture| live.contains(texture)) {
                        keep[index] = true;
                        for texture in &compute.writes {
                            live.remove(texture);
                        }
                        live.extend(compute.reads.iter().copied());
                    }
                }
                Pass::BufferUpload { .. }
                | Pass::MixedCompute(_)
                | Pass::BufferCompute(_)
                | Pass::ExternalInference(_) => {}
            }
        }

        let original_passes = self.passes.len();
        self.passes = self
            .passes
            .into_iter()
            .enumerate()
            .filter_map(|(index, pass)| keep[index].then_some(pass))
            .collect();
        Ok((
            self,
            OptimizationReport {
                original_passes,
                retained_passes: original_passes - (keep.iter().filter(|value| !**value).count()),
            },
        ))
    }

    /// Removes external inference passes that cannot contribute to the requested tensor output.
    ///
    /// G0 tensor plans contain only external inference boundaries, so this method retains their
    /// complete transitive input chain while preserving the validated order established by
    /// [`RenderGraph::finish`].
    pub fn optimize_for_tensor(
        mut self,
        output: TensorId,
    ) -> Result<(Self, OptimizationReport), GraphError> {
        let output_resource = self
            .tensor(output)
            .ok_or(GraphError::UnknownTensor { tensor: output })?;
        if !output_resource.external
            && !self.passes.iter().any(|pass| {
                matches!(pass, Pass::ExternalInference(inference) if inference.outputs.iter().any(|binding| binding.tensor == output))
            })
        {
            return Err(GraphError::TensorOutputNotProduced { tensor: output });
        }

        let mut live = HashSet::from([output]);
        let mut keep = vec![false; self.passes.len()];
        for (index, pass) in self.passes.iter().enumerate().rev() {
            let Pass::ExternalInference(inference) = pass else {
                continue;
            };
            if inference
                .outputs
                .iter()
                .any(|binding| live.contains(&binding.tensor))
            {
                keep[index] = true;
                for binding in &inference.outputs {
                    live.remove(&binding.tensor);
                }
                live.extend(inference.inputs.iter().map(|binding| binding.tensor));
            }
        }

        let original_passes = self.passes.len();
        self.passes = self
            .passes
            .into_iter()
            .enumerate()
            .filter_map(|(index, pass)| keep[index].then_some(pass))
            .collect();
        Ok((
            self,
            OptimizationReport {
                original_passes,
                retained_passes: original_passes - keep.iter().filter(|value| !**value).count(),
            },
        ))
    }

    /// Computes a stable process-local cache key for this plan and backend capability set.
    ///
    /// The key changes when resource descriptors, semantic metadata, upload sizes, pass
    /// parameters, shader identities or sources, and advertised backend capabilities change.
    /// Per-frame upload contents are deliberately excluded so a reusable plan cache does not
    /// miss on every frame. The key is a cache index, not a cryptographic digest or a
    /// cross-process serialization format.
    pub fn cache_key(&self, capabilities: BackendCapabilities) -> u64 {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        capabilities.dimensions.hash(&mut hasher);
        capabilities.formats.hash(&mut hasher);
        capabilities
            .max_additional_sampled_resources
            .hash(&mut hasher);
        capabilities.supports_native_shaders.hash(&mut hasher);
        for resource in &self.textures {
            resource.id.hash(&mut hasher);
            resource.desc.hash(&mut hasher);
            resource.external.hash(&mut hasher);
            hash_image(resource.image.as_ref(), &mut hasher);
        }
        for resource in &self.buffers {
            resource.id.hash(&mut hasher);
            resource.desc.hash(&mut hasher);
            resource.external.hash(&mut hasher);
        }
        for resource in &self.tensors {
            resource.id.hash(&mut hasher);
            resource.label.hash(&mut hasher);
            resource.descriptor.hash(&mut hasher);
            resource.external.hash(&mut hasher);
        }
        for pass in &self.passes {
            match pass {
                Pass::Upload { texture, data } => {
                    0_u8.hash(&mut hasher);
                    texture.hash(&mut hasher);
                    data.len().hash(&mut hasher);
                }
                Pass::Compute(compute) => {
                    1_u8.hash(&mut hasher);
                    compute.label.hash(&mut hasher);
                    compute.shader.hash(&mut hasher);
                    compute.reads.hash(&mut hasher);
                    compute.writes.hash(&mut hasher);
                    compute.workgroups.hash(&mut hasher);
                    compute.parameters.hash(&mut hasher);
                }
                Pass::MixedCompute(compute) => {
                    4_u8.hash(&mut hasher);
                    compute.label.hash(&mut hasher);
                    compute.shader.hash(&mut hasher);
                    compute.reads.hash(&mut hasher);
                    compute.writes.hash(&mut hasher);
                    compute.buffer_bindings.hash(&mut hasher);
                    compute.buffer_reads.hash(&mut hasher);
                    compute.buffer_writes.hash(&mut hasher);
                    compute.workgroups.hash(&mut hasher);
                    compute.parameters.hash(&mut hasher);
                }
                Pass::BufferUpload { buffer, data } => {
                    2_u8.hash(&mut hasher);
                    buffer.hash(&mut hasher);
                    data.len().hash(&mut hasher);
                }
                Pass::BufferCompute(compute) => {
                    3_u8.hash(&mut hasher);
                    compute.label.hash(&mut hasher);
                    compute.shader.hash(&mut hasher);
                    compute.reads.hash(&mut hasher);
                    compute.writes.hash(&mut hasher);
                    compute.bindings.hash(&mut hasher);
                    compute.workgroups.hash(&mut hasher);
                    compute.parameters.hash(&mut hasher);
                }
                Pass::ExternalInference(inference) => {
                    5_u8.hash(&mut hasher);
                    inference.hash(&mut hasher);
                }
            }
        }
        self.shader_sources.hash(&mut hasher);
        self.history_textures.hash(&mut hasher);
        hasher.finish()
    }
}

fn is_pure_pointwise_shader(shader: &str) -> bool {
    matches!(
        shader,
        "motionforge.levels"
            | "motionforge.exposure"
            | "motionforge.brightness-contrast"
            | "motionforge.gamma"
            | "motionforge.white-balance"
            | "motionforge.lift-gamma-gain"
            | "motionforge.saturation"
            | "motionforge.vibrance"
            | "motionforge.hue-rotate"
            | "motionforge.color-grade"
            | "motionforge.deflicker"
    )
}

const FUSED_EXPOSURE_GAMMA_WGSL: &str = r#"
struct Params { exposure: vec4<f32>, gamma: vec4<f32>, };
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(input_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let pixel = textureLoad(input_texture, vec2<i32>(id.xy), 0);
    let exposed = max(pixel.rgb * pow(2.0, params.exposure.x), vec3<f32>(0.0));
    let corrected = pow(exposed, vec3<f32>(1.0 / params.gamma.x));
    textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(corrected, pixel.a));
}
"#;

/// Summary of dead-pass elimination performed for one graph output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptimizationReport {
    /// Number of passes before optimization.
    pub original_passes: usize,
    /// Number of passes retained for the selected output.
    pub retained_passes: usize,
}

/// A pair of adjacent built-in pointwise passes that may be fused by a backend optimizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FusionCandidate {
    /// Earlier pass in the immutable plan.
    pub first: PassId,
    /// Later pass consuming the earlier pass output.
    pub second: PassId,
}

/// Summary of executable pointwise fusion performed on a render plan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FusionReport {
    /// Number of adjacent pass pairs replaced by fused dispatches.
    pub fused_passes: usize,
}

/// A backend-neutral lowered tile schedule for one render-plan output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileExecutionPlan {
    output: TextureId,
    grid: TileGrid,
    windows: Vec<TileWindow>,
    pass_count: usize,
}

impl TileExecutionPlan {
    /// Returns the logical output resource lowered by this schedule.
    pub const fn output(&self) -> TextureId {
        self.output
    }

    /// Returns the source tile grid used by the lowering.
    pub const fn grid(&self) -> TileGrid {
        self.grid
    }

    /// Returns selected windows in deterministic row-major order.
    pub fn windows(&self) -> &[TileWindow] {
        &self.windows
    }

    /// Returns the number of passes a tile-aware backend must lower per window.
    pub const fn pass_count(&self) -> usize {
        self.pass_count
    }
}

/// Errors returned while lowering a render plan into tile windows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TileLoweringError {
    /// The requested output does not belong to the plan.
    UnknownTexture { texture: TextureId },
    /// The tile grid and logical resource describe different extents.
    ExtentMismatch { expected: Extent, actual: Extent },
    /// The tile grid rejected the requested ROI.
    Grid(TileGridError),
}

impl fmt::Display for TileLoweringError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownTexture { texture } => {
                write!(formatter, "unknown tile output {texture:?}")
            }
            Self::ExtentMismatch { expected, actual } => write!(
                formatter,
                "tile extent {actual:?} does not match resource extent {expected:?}"
            ),
            Self::Grid(error) => write!(formatter, "invalid tile grid: {error}"),
        }
    }
}

impl Error for TileLoweringError {}

fn hash_image<H: Hasher>(image: Option<&ImageDesc>, hasher: &mut H) {
    match image {
        None => 0_u8.hash(hasher),
        Some(image) => {
            1_u8.hash(hasher);
            image.texture.hash(hasher);
            image.kind.hash(hasher);
            image.color.hash(hasher);
            image.channels.hash(hasher);
        }
    }
}

/// A mutable builder for graph-local resources and passes.
#[derive(Default)]
pub struct RenderGraph {
    textures: Vec<TextureResource>,
    buffers: Vec<BufferResource>,
    tensors: Vec<TensorResource>,
    passes: Vec<Pass>,
    shader_sources: Vec<(ShaderId, String)>,
    history_textures: Vec<TextureId>,
}

impl RenderGraph {
    /// Creates an empty graph.
    pub const fn new() -> Self {
        Self {
            textures: Vec::new(),
            buffers: Vec::new(),
            tensors: Vec::new(),
            passes: Vec::new(),
            shader_sources: Vec::new(),
            history_textures: Vec::new(),
        }
    }

    /// Declares a transient logical texture.
    pub fn create_texture(&mut self, desc: TextureDesc) -> Result<TextureId, GraphError> {
        desc.validate().map_err(GraphError::InvalidDescriptor)?;
        let id = TextureId(self.textures.len() as u32);
        self.textures.push(TextureResource {
            id,
            desc,
            external: false,
            image: None,
        });
        Ok(id)
    }

    /// Imports a caller-owned logical texture into the graph.
    pub fn import_texture(&mut self, desc: TextureDesc) -> Result<TextureId, GraphError> {
        desc.validate().map_err(GraphError::InvalidDescriptor)?;
        let id = TextureId(self.textures.len() as u32);
        self.textures.push(TextureResource {
            id,
            desc,
            external: true,
            image: None,
        });
        Ok(id)
    }

    /// Imports a logical texture resolved from a persistent temporal history binding.
    pub fn import_history_texture(&mut self, desc: TextureDesc) -> Result<TextureId, GraphError> {
        desc.validate().map_err(GraphError::InvalidDescriptor)?;
        let id = TextureId(self.textures.len() as u32);
        self.textures.push(TextureResource {
            id,
            desc,
            external: true,
            image: None,
        });
        self.history_textures.push(id);
        Ok(id)
    }

    /// Declares a transient texture together with semantic image metadata.
    pub fn create_image(&mut self, image: ImageDesc) -> Result<TextureId, GraphError> {
        image
            .texture
            .validate()
            .map_err(GraphError::InvalidDescriptor)?;
        let id = TextureId(self.textures.len() as u32);
        self.textures.push(TextureResource {
            id,
            desc: image.texture,
            external: false,
            image: Some(image),
        });
        Ok(id)
    }

    /// Imports a caller-owned texture together with semantic image metadata.
    pub fn import_image(&mut self, image: ImageDesc) -> Result<TextureId, GraphError> {
        image
            .texture
            .validate()
            .map_err(GraphError::InvalidDescriptor)?;
        let id = TextureId(self.textures.len() as u32);
        self.textures.push(TextureResource {
            id,
            desc: image.texture,
            external: true,
            image: Some(image),
        });
        Ok(id)
    }

    /// Declares a transient logical buffer.
    pub fn create_buffer(&mut self, desc: BufferDesc) -> Result<BufferId, GraphError> {
        desc.validate().map_err(GraphError::InvalidDescriptor)?;
        let id = BufferId(self.buffers.len() as u32);
        self.buffers.push(BufferResource {
            id,
            desc,
            external: false,
        });
        Ok(id)
    }

    /// Imports a caller-owned logical buffer into the graph.
    pub fn import_buffer(&mut self, desc: BufferDesc) -> Result<BufferId, GraphError> {
        desc.validate().map_err(GraphError::InvalidDescriptor)?;
        let id = BufferId(self.buffers.len() as u32);
        self.buffers.push(BufferResource {
            id,
            desc,
            external: true,
        });
        Ok(id)
    }

    /// Declares a transient tensor for a future external operation.
    pub fn create_tensor(&mut self, mut resource: TensorResource) -> Result<TensorId, GraphError> {
        validate_graph_tensor_descriptor(&resource.descriptor)?;
        if resource.label.is_empty() {
            return Err(GraphError::EmptyTensorLabel);
        }
        let id = TensorId(self.tensors.len() as u32);
        resource.id = id;
        resource.external = false;
        self.tensors.push(resource);
        Ok(id)
    }

    /// Imports a caller-owned host or backend-staging tensor for a future external operation.
    pub fn import_tensor(&mut self, mut resource: TensorResource) -> Result<TensorId, GraphError> {
        validate_graph_tensor_descriptor(&resource.descriptor)?;
        if resource.label.is_empty() {
            return Err(GraphError::EmptyTensorLabel);
        }
        let id = TensorId(self.tensors.len() as u32);
        resource.id = id;
        resource.external = true;
        self.tensors.push(resource);
        Ok(id)
    }

    /// Returns the descriptor of a declared logical tensor.
    pub fn tensor_descriptor(&self, tensor: TensorId) -> Option<&TensorDescriptor> {
        self.tensor_resource(tensor)
            .map(|resource| &resource.descriptor)
    }

    /// Returns one graph-owned tensor resource by identifier.
    pub fn tensor(&self, tensor: TensorId) -> Option<&TensorResource> {
        self.tensor_resource(tensor)
    }

    /// Validates that graph tensors carry enough metadata for a future physical interop plan.
    ///
    /// This method performs no provider discovery and never claims that a native allocation is
    /// importable. A concrete adapter must still negotiate capabilities before execution.
    pub fn validate_zero_copy(&self, request: ZeroCopyRequest) -> Result<ZeroCopyPlan, GraphError> {
        if !self
            .tensors
            .iter()
            .any(|resource| resource.descriptor.memory == TensorMemory::SharedExternal)
        {
            return Err(GraphError::ZeroCopy(Box::new(
                ZeroCopyError::CapabilityMissing {
                    provider: requested_zero_copy_provider(&request),
                    reason: "the graph has no shared external tensor resource".into(),
                },
            )));
        }
        Err(GraphError::ZeroCopy(Box::new(
            ZeroCopyError::CapabilityMissing {
                provider: requested_zero_copy_provider(&request),
                reason: "physical provider capabilities were not supplied to the neutral graph"
                    .into(),
            },
        )))
    }

    /// Adds a validated external inference boundary to the graph.
    ///
    /// This G0 method only records graph structure. It neither creates an external runtime nor
    /// submits backend work; segmented execution begins in G1.
    pub fn add_external_inference_pass(
        &mut self,
        pass: ExternalInferencePass,
    ) -> Result<PassId, GraphError> {
        if pass.label.is_empty() {
            return Err(GraphError::EmptyExternalPassLabel);
        }
        if pass.operation.is_empty() || pass.identity.runtime_abi.is_empty() {
            return Err(GraphError::InvalidExternalOperation { label: pass.label });
        }
        if pass.inputs.is_empty() {
            return Err(GraphError::MissingExternalInputs { label: pass.label });
        }
        if pass.outputs.is_empty() {
            return Err(GraphError::MissingExternalOutputs { label: pass.label });
        }
        if matches!(&pass.provider, ProviderPolicy::Preferred(providers) if providers.is_empty()) {
            return Err(GraphError::EmptyPreferredProviders { label: pass.label });
        }

        let mut names = HashSet::new();
        let mut tensors = HashSet::new();
        for binding in pass.inputs.iter().chain(pass.outputs.iter()) {
            if binding.name.is_empty() {
                return Err(GraphError::EmptyExternalBindingName { label: pass.label });
            }
            if !names.insert(binding.name.as_str()) {
                return Err(GraphError::DuplicateExternalBindingName {
                    label: pass.label,
                    name: binding.name.clone(),
                });
            }
            let resource =
                self.tensor_resource(binding.tensor)
                    .ok_or(GraphError::UnknownTensor {
                        tensor: binding.tensor,
                    })?;
            binding
                .descriptor
                .validate()
                .map_err(GraphError::InvalidTensorDescriptor)?;
            if resource.descriptor != binding.descriptor {
                return Err(GraphError::ExternalTensorDescriptorMismatch {
                    label: pass.label,
                    tensor: binding.tensor,
                });
            }
            if !tensors.insert(binding.tensor) {
                return Err(GraphError::ExternalTensorAlias {
                    label: pass.label,
                    tensor: binding.tensor,
                });
            }
        }

        let id = PassId(self.passes.len() as u32);
        self.passes.push(Pass::ExternalInference(pass));
        Ok(id)
    }

    /// Returns the descriptor of a declared logical buffer.
    pub fn buffer_desc(&self, buffer: BufferId) -> Option<BufferDesc> {
        self.buffers
            .get(buffer.0 as usize)
            .filter(|resource| resource.id == buffer)
            .map(|resource| resource.desc)
    }

    /// Returns the descriptor of a declared logical texture.
    pub fn texture_desc(&self, texture: TextureId) -> Option<TextureDesc> {
        self.textures
            .get(texture.0 as usize)
            .filter(|resource| resource.id == texture)
            .map(|resource| resource.desc)
    }

    /// Returns semantic image metadata for a resource when it was declared with `create_image`
    /// or `import_image`.
    pub fn image_desc(&self, texture: TextureId) -> Option<&ImageDesc> {
        self.textures
            .get(texture.0 as usize)
            .filter(|resource| resource.id == texture)
            .and_then(|resource| resource.image.as_ref())
    }

    /// Adds a compute pass after checking all referenced resources and dispatch dimensions.
    pub fn add_compute_pass(&mut self, pass: ComputePass) -> Result<PassId, GraphError> {
        if pass.workgroups.contains(&0) {
            return Err(GraphError::ZeroDispatch { label: pass.label });
        }

        for texture in pass.reads.iter().chain(pass.writes.iter()) {
            if !self.has_texture(*texture) {
                return Err(GraphError::UnknownTexture { texture: *texture });
            }
        }

        for texture in &pass.reads {
            let resource = self.texture_resource(*texture).expect("validated texture");
            if !resource.desc.usage.contains(TextureUsage::SAMPLED) {
                return Err(GraphError::MissingTextureUsage {
                    texture: *texture,
                    required: TextureUsage::SAMPLED,
                });
            }
        }
        for texture in &pass.writes {
            if self.history_textures.contains(texture) {
                return Err(GraphError::HistoryWrite { texture: *texture });
            }
            let resource = self.texture_resource(*texture).expect("validated texture");
            if !resource.desc.usage.contains(TextureUsage::STORAGE) {
                return Err(GraphError::MissingTextureUsage {
                    texture: *texture,
                    required: TextureUsage::STORAGE,
                });
            }
        }

        if pass
            .writes
            .iter()
            .any(|texture| pass.reads.contains(texture))
        {
            return Err(GraphError::ReadWriteAlias { label: pass.label });
        }

        let id = PassId(self.passes.len() as u32);
        self.passes.push(Pass::Compute(pass));
        Ok(id)
    }

    /// Adds a storage-buffer compute pass after validating resources and binding metadata.
    pub fn add_buffer_compute_pass(
        &mut self,
        pass: BufferComputePass,
    ) -> Result<PassId, GraphError> {
        if pass.workgroups.contains(&0) {
            return Err(GraphError::ZeroDispatch { label: pass.label });
        }

        for buffer in pass.reads.iter().chain(pass.writes.iter()) {
            if !self.has_buffer(*buffer) {
                return Err(GraphError::UnknownBuffer { buffer: *buffer });
            }
        }
        if pass.writes.iter().any(|buffer| pass.reads.contains(buffer)) {
            return Err(GraphError::ReadWriteBufferAlias { label: pass.label });
        }

        let mut slots = HashSet::new();
        for binding in &pass.bindings {
            if !slots.insert(binding.slot) {
                return Err(GraphError::DuplicateBindingSlot {
                    label: pass.label,
                    slot: binding.slot,
                });
            }
            if !self.has_buffer(binding.buffer) {
                return Err(GraphError::UnknownBuffer {
                    buffer: binding.buffer,
                });
            }
            let resource = self
                .buffer_resource(binding.buffer)
                .expect("validated buffer");
            if !resource.desc.usage.contains(BufferUsage::STORAGE) {
                return Err(GraphError::MissingBufferUsage {
                    buffer: binding.buffer,
                    required: BufferUsage::STORAGE,
                });
            }
            if let Some(range) = binding.range {
                range
                    .validate(resource.desc)
                    .map_err(GraphError::InvalidBufferRange)?;
            }
            let declared = match binding.access {
                Access::Read => pass.reads.contains(&binding.buffer),
                Access::Write => pass.writes.contains(&binding.buffer),
                Access::ReadWrite => {
                    pass.reads.contains(&binding.buffer) && pass.writes.contains(&binding.buffer)
                }
            };
            if !declared {
                return Err(GraphError::BindingAccessMismatch {
                    label: pass.label,
                    buffer: binding.buffer,
                    access: binding.access,
                });
            }
        }

        let id = PassId(self.passes.len() as u32);
        self.passes.push(Pass::BufferCompute(pass));
        Ok(id)
    }

    /// Adds a mixed texture/storage-buffer compute pass after validating every binding.
    pub fn add_mixed_compute_pass(&mut self, pass: MixedComputePass) -> Result<PassId, GraphError> {
        if pass.workgroups.contains(&0) {
            return Err(GraphError::ZeroDispatch { label: pass.label });
        }
        if pass.reads.len() > 1 || pass.writes.len() > 1 {
            return Err(GraphError::MixedTextureArity { label: pass.label });
        }
        for texture in pass.reads.iter().chain(pass.writes.iter()) {
            if !self.has_texture(*texture) {
                return Err(GraphError::UnknownTexture { texture: *texture });
            }
        }
        for texture in &pass.reads {
            let resource = self.texture_resource(*texture).expect("validated texture");
            if !resource.desc.usage.contains(TextureUsage::SAMPLED) {
                return Err(GraphError::MissingTextureUsage {
                    texture: *texture,
                    required: TextureUsage::SAMPLED,
                });
            }
        }
        for texture in &pass.writes {
            if self.history_textures.contains(texture) {
                return Err(GraphError::HistoryWrite { texture: *texture });
            }
            let resource = self.texture_resource(*texture).expect("validated texture");
            if !resource.desc.usage.contains(TextureUsage::STORAGE) {
                return Err(GraphError::MissingTextureUsage {
                    texture: *texture,
                    required: TextureUsage::STORAGE,
                });
            }
        }
        if pass
            .reads
            .iter()
            .any(|texture| pass.writes.contains(texture))
        {
            return Err(GraphError::ReadWriteAlias { label: pass.label });
        }
        let mut slots = HashSet::new();
        for binding in &pass.buffer_bindings {
            if !slots.insert(binding.slot) {
                return Err(GraphError::DuplicateBindingSlot {
                    label: pass.label,
                    slot: binding.slot,
                });
            }
            if !self.has_buffer(binding.buffer) {
                return Err(GraphError::UnknownBuffer {
                    buffer: binding.buffer,
                });
            }
            let resource = self
                .buffer_resource(binding.buffer)
                .expect("validated buffer");
            if !resource.desc.usage.contains(BufferUsage::STORAGE) {
                return Err(GraphError::MissingBufferUsage {
                    buffer: binding.buffer,
                    required: BufferUsage::STORAGE,
                });
            }
            if let Some(range) = binding.range {
                range
                    .validate(resource.desc)
                    .map_err(GraphError::InvalidBufferRange)?;
            }
            let declared = match binding.access {
                Access::Read => pass.buffer_reads.contains(&binding.buffer),
                Access::Write => pass.buffer_writes.contains(&binding.buffer),
                Access::ReadWrite => {
                    pass.buffer_reads.contains(&binding.buffer)
                        && pass.buffer_writes.contains(&binding.buffer)
                }
            };
            if !declared {
                return Err(GraphError::BindingAccessMismatch {
                    label: pass.label,
                    buffer: binding.buffer,
                    access: binding.access,
                });
            }
        }
        let expected_slot = (pass.reads.len() + pass.writes.len()) as u32;
        if pass
            .buffer_bindings
            .iter()
            .enumerate()
            .any(|(index, binding)| binding.slot != expected_slot + index as u32)
        {
            return Err(GraphError::NonSequentialBindingSlot { label: pass.label });
        }
        let id = PassId(self.passes.len() as u32);
        self.passes.push(Pass::MixedCompute(pass));
        Ok(id)
    }

    /// Registers portable WGSL for a logical shader used by a compute pass.
    pub fn register_wgsl(
        &mut self,
        shader: ShaderId,
        source: impl Into<String>,
    ) -> Result<(), GraphError> {
        let source = source.into();
        if let Some((_, existing)) = self.shader_sources.iter().find(|(id, _)| id == &shader) {
            if existing != &source {
                return Err(GraphError::ShaderSourceConflict { shader });
            }
            return Ok(());
        }
        self.shader_sources.push((shader, source));
        Ok(())
    }

    /// Adds an explicit tightly packed upload operation for an RGBA8 texture.
    pub fn add_upload(&mut self, texture: TextureId, data: Vec<u8>) -> Result<PassId, GraphError> {
        let resource = self
            .textures
            .get(texture.0 as usize)
            .filter(|resource| resource.id == texture)
            .ok_or(GraphError::UnknownTexture { texture })?;
        if !resource.desc.usage.contains(TextureUsage::COPY_DST) {
            return Err(GraphError::MissingTextureUsage {
                texture,
                required: TextureUsage::COPY_DST,
            });
        }
        let expected = resource
            .desc
            .extent
            .element_count()
            .and_then(|pixels| pixels.checked_mul(resource.desc.format.bytes_per_texel()))
            .ok_or(GraphError::UploadTooLarge { texture })?;
        if data.len() != expected {
            return Err(GraphError::UploadLength {
                texture,
                expected,
                actual: data.len(),
            });
        }

        let id = PassId(self.passes.len() as u32);
        self.passes.push(Pass::Upload { texture, data });
        Ok(id)
    }

    /// Adds a tightly packed upload operation for a logical buffer.
    pub fn add_buffer_upload(
        &mut self,
        buffer: BufferId,
        data: Vec<u8>,
    ) -> Result<PassId, GraphError> {
        let resource = self
            .buffers
            .get(buffer.0 as usize)
            .filter(|resource| resource.id == buffer)
            .ok_or(GraphError::UnknownBuffer { buffer })?;
        if !resource.desc.usage.contains(BufferUsage::COPY_DST) {
            return Err(GraphError::MissingBufferUsage {
                buffer,
                required: BufferUsage::COPY_DST,
            });
        }
        let expected = usize::try_from(resource.desc.size)
            .map_err(|_| GraphError::BufferUploadTooLarge { buffer })?;
        if data.len() != expected {
            return Err(GraphError::BufferUploadLength {
                buffer,
                expected,
                actual: data.len(),
            });
        }
        let id = PassId(self.passes.len() as u32);
        self.passes.push(Pass::BufferUpload { buffer, data });
        Ok(id)
    }

    /// Validates and freezes the graph into an immutable render plan.
    pub fn finish(self) -> Result<RenderPlan, GraphError> {
        let mut writers = HashMap::<TextureId, Vec<usize>>::new();
        let mut buffer_writers = HashMap::<BufferId, Vec<usize>>::new();
        let mut tensor_writers = HashMap::<TensorId, Vec<usize>>::new();
        for (index, pass) in self.passes.iter().enumerate() {
            match pass {
                Pass::Upload { texture, .. } => {
                    writers.entry(*texture).or_default().push(index);
                }
                Pass::BufferUpload { buffer, .. } => {
                    buffer_writers.entry(*buffer).or_default().push(index);
                }
                Pass::Compute(compute) => {
                    for texture in &compute.writes {
                        writers.entry(*texture).or_default().push(index);
                    }
                }
                Pass::MixedCompute(compute) => {
                    for texture in &compute.writes {
                        writers.entry(*texture).or_default().push(index);
                    }
                    for buffer in &compute.buffer_writes {
                        buffer_writers.entry(*buffer).or_default().push(index);
                    }
                }
                Pass::BufferCompute(compute) => {
                    for buffer in &compute.writes {
                        buffer_writers.entry(*buffer).or_default().push(index);
                    }
                }
                Pass::ExternalInference(inference) => {
                    for binding in &inference.outputs {
                        tensor_writers
                            .entry(binding.tensor)
                            .or_default()
                            .push(index);
                    }
                }
            }
        }

        let mut edges = vec![HashSet::<usize>::new(); self.passes.len()];
        let mut add_edge = |from: usize, to: usize| {
            if from != to && edges[from].insert(to) {
                // The indegree is calculated after all edges are known.
            }
        };
        for (texture, texture_writers) in &writers {
            for pair in texture_writers.windows(2) {
                add_edge(pair[0], pair[1]);
            }
            for (index, pass) in self.passes.iter().enumerate() {
                if !pass_reads(pass, *texture) {
                    continue;
                }
                let writer = texture_writers
                    .iter()
                    .rev()
                    .find(|writer| **writer < index)
                    .or_else(|| texture_writers.first())
                    .copied();
                if let Some(writer) = writer {
                    add_edge(writer, index);
                } else if !self
                    .textures
                    .get(texture.0 as usize)
                    .is_some_and(|resource| resource.external)
                {
                    return Err(GraphError::ReadBeforeWrite { texture: *texture });
                }
            }
        }
        for (buffer, resource_writers) in &buffer_writers {
            for pair in resource_writers.windows(2) {
                add_edge(pair[0], pair[1]);
            }
            for (index, pass) in self.passes.iter().enumerate() {
                if !pass_reads_buffer(pass, *buffer) {
                    continue;
                }
                let writer = resource_writers
                    .iter()
                    .rev()
                    .find(|writer| **writer < index)
                    .or_else(|| resource_writers.first())
                    .copied();
                if let Some(writer) = writer {
                    add_edge(writer, index);
                } else if !self
                    .buffers
                    .get(buffer.0 as usize)
                    .is_some_and(|resource| resource.external)
                {
                    return Err(GraphError::ReadBeforeWriteBuffer { buffer: *buffer });
                }
            }
        }
        for (tensor, tensor_writers) in &tensor_writers {
            for pair in tensor_writers.windows(2) {
                add_edge(pair[0], pair[1]);
            }
            for (index, pass) in self.passes.iter().enumerate() {
                if !pass_reads_tensor(pass, *tensor) {
                    continue;
                }
                let writer = tensor_writers
                    .iter()
                    .rev()
                    .find(|writer| **writer < index)
                    .or_else(|| tensor_writers.first())
                    .copied();
                if let Some(writer) = writer {
                    add_edge(writer, index);
                } else if !self
                    .tensors
                    .get(tensor.0 as usize)
                    .is_some_and(|resource| resource.external)
                {
                    return Err(GraphError::ReadBeforeWriteTensor { tensor: *tensor });
                }
            }
        }
        for pass in &self.passes {
            match pass {
                Pass::Compute(compute) => {
                    for texture in &compute.reads {
                        let imported = self
                            .textures
                            .get(texture.0 as usize)
                            .is_some_and(|resource| resource.external);
                        if !imported && !writers.contains_key(texture) {
                            return Err(GraphError::ReadBeforeWrite { texture: *texture });
                        }
                    }
                }
                Pass::MixedCompute(compute) => {
                    for texture in &compute.reads {
                        let imported = self
                            .textures
                            .get(texture.0 as usize)
                            .is_some_and(|resource| resource.external);
                        if !imported && !writers.contains_key(texture) {
                            return Err(GraphError::ReadBeforeWrite { texture: *texture });
                        }
                    }
                    for buffer in &compute.buffer_reads {
                        let imported = self
                            .buffers
                            .get(buffer.0 as usize)
                            .is_some_and(|resource| resource.external);
                        if !imported && !buffer_writers.contains_key(buffer) {
                            return Err(GraphError::ReadBeforeWriteBuffer { buffer: *buffer });
                        }
                    }
                }
                Pass::BufferCompute(compute) => {
                    for buffer in &compute.reads {
                        let imported = self
                            .buffers
                            .get(buffer.0 as usize)
                            .is_some_and(|resource| resource.external);
                        if !imported && !buffer_writers.contains_key(buffer) {
                            return Err(GraphError::ReadBeforeWriteBuffer { buffer: *buffer });
                        }
                    }
                }
                Pass::ExternalInference(inference) => {
                    for binding in &inference.inputs {
                        let imported = self
                            .tensors
                            .get(binding.tensor.0 as usize)
                            .is_some_and(|resource| resource.external);
                        if !imported && !tensor_writers.contains_key(&binding.tensor) {
                            return Err(GraphError::ReadBeforeWriteTensor {
                                tensor: binding.tensor,
                            });
                        }
                    }
                }
                Pass::Upload { .. } | Pass::BufferUpload { .. } => {}
            }
        }

        let mut indegree = vec![0_usize; self.passes.len()];
        for outgoing in &edges {
            for &target in outgoing {
                indegree[target] += 1;
            }
        }
        let mut ready = (0..self.passes.len())
            .filter(|index| indegree[*index] == 0)
            .collect::<BTreeSet<_>>();
        let mut order = Vec::with_capacity(self.passes.len());
        while let Some(index) = ready.pop_first() {
            order.push(index);
            for &target in &edges[index] {
                indegree[target] -= 1;
                if indegree[target] == 0 {
                    ready.insert(target);
                }
            }
        }
        if order.len() != self.passes.len() {
            return Err(GraphError::DependencyCycle);
        }
        let passes = order
            .into_iter()
            .map(|index| self.passes[index].clone())
            .collect();

        Ok(RenderPlan {
            textures: self.textures,
            buffers: self.buffers,
            tensors: self.tensors,
            passes,
            shader_sources: self.shader_sources,
            history_textures: self.history_textures,
        })
    }

    fn has_texture(&self, id: TextureId) -> bool {
        self.textures
            .get(id.0 as usize)
            .is_some_and(|resource| resource.id == id)
    }

    fn has_buffer(&self, id: BufferId) -> bool {
        self.buffers
            .get(id.0 as usize)
            .is_some_and(|resource| resource.id == id)
    }

    fn texture_resource(&self, id: TextureId) -> Option<&TextureResource> {
        self.textures
            .get(id.0 as usize)
            .filter(|resource| resource.id == id)
    }

    fn buffer_resource(&self, id: BufferId) -> Option<&BufferResource> {
        self.buffers
            .get(id.0 as usize)
            .filter(|resource| resource.id == id)
    }

    fn tensor_resource(&self, id: TensorId) -> Option<&TensorResource> {
        self.tensors
            .get(id.0 as usize)
            .filter(|resource| resource.id == id)
    }
}

fn pass_reads(pass: &Pass, texture: TextureId) -> bool {
    match pass {
        Pass::Upload { .. }
        | Pass::BufferUpload { .. }
        | Pass::BufferCompute(_)
        | Pass::ExternalInference(_) => false,
        Pass::Compute(compute) => compute.reads.contains(&texture),
        Pass::MixedCompute(compute) => compute.reads.contains(&texture),
    }
}

fn pass_reads_buffer(pass: &Pass, buffer: BufferId) -> bool {
    match pass {
        Pass::BufferCompute(compute) => compute.reads.contains(&buffer),
        Pass::MixedCompute(compute) => compute.buffer_reads.contains(&buffer),
        Pass::Upload { .. }
        | Pass::BufferUpload { .. }
        | Pass::Compute(_)
        | Pass::ExternalInference(_) => false,
    }
}

fn pass_reads_tensor(pass: &Pass, tensor: TensorId) -> bool {
    matches!(pass, Pass::ExternalInference(inference) if inference.inputs.iter().any(|binding| binding.tensor == tensor))
}

fn validate_graph_tensor_descriptor(descriptor: &TensorDescriptor) -> Result<(), GraphError> {
    match descriptor.memory {
        TensorMemory::Host | TensorMemory::BackendStaging => descriptor
            .validate()
            .map_err(GraphError::InvalidTensorDescriptor),
        TensorMemory::ProviderDevice | TensorMemory::SharedExternal => {
            let TensorShape::Static(shape) = &descriptor.shape else {
                return Err(GraphError::InvalidTensorDescriptor(
                    TensorDescriptorError::SymbolicShapeUnsupported,
                ));
            };
            if shape.is_empty() || shape.contains(&0) {
                return Err(GraphError::InvalidTensorDescriptor(if shape.is_empty() {
                    TensorDescriptorError::EmptyShape
                } else {
                    TensorDescriptorError::ZeroDimension
                }));
            }
            if descriptor.scalar != ScalarType::F32 || descriptor.layout != TensorLayout::NHWC {
                return Err(GraphError::InvalidTensorDescriptor(
                    TensorDescriptorError::UnsupportedMemory {
                        memory: descriptor.memory,
                    },
                ));
            }
            Ok(())
        }
    }
}

fn requested_zero_copy_provider(request: &ZeroCopyRequest) -> ProviderKind {
    match &request.provider {
        ProviderPolicy::Required(provider) | ProviderPolicy::RequiredWithSync { provider, .. } => {
            *provider
        }
        ProviderPolicy::Preferred(providers) => {
            providers.first().copied().unwrap_or(ProviderKind::Cpu)
        }
        ProviderPolicy::Auto => ProviderKind::Cpu,
    }
}

/// Errors returned while building or validating a render graph.
#[derive(Debug, PartialEq, Eq)]
pub enum GraphError {
    /// A resource descriptor is invalid.
    InvalidDescriptor(DescriptorError),
    /// A tensor descriptor is outside the implemented neutral graph contract.
    InvalidTensorDescriptor(TensorDescriptorError),
    /// The graph cannot prove a physical external-memory contract without a provider adapter.
    ZeroCopy(Box<ZeroCopyError>),
    /// A pass references a resource that is not declared in this graph.
    UnknownTexture { texture: TextureId },
    /// A pass references a buffer that is not declared in this graph.
    UnknownBuffer { buffer: BufferId },
    /// A pass references a tensor that is not declared in this graph.
    UnknownTensor { tensor: TensorId },
    /// A tensor resource needs a non-empty diagnostic label.
    EmptyTensorLabel,
    /// An external inference pass needs a non-empty diagnostic label.
    EmptyExternalPassLabel,
    /// An external inference pass has no stable operation or runtime ABI identity.
    InvalidExternalOperation { label: String },
    /// An external inference pass must bind at least one input tensor.
    MissingExternalInputs { label: String },
    /// An external inference pass must bind at least one output tensor.
    MissingExternalOutputs { label: String },
    /// A preferred provider policy has no candidates.
    EmptyPreferredProviders { label: String },
    /// An external inference binding name is empty.
    EmptyExternalBindingName { label: String },
    /// Two external input/output bindings use the same name.
    DuplicateExternalBindingName { label: String, name: String },
    /// An external operation binding does not match its graph tensor descriptor.
    ExternalTensorDescriptorMismatch { label: String, tensor: TensorId },
    /// A tensor is bound more than once by an external pass.
    ExternalTensorAlias { label: String, tensor: TensorId },
    /// A compute pass has a zero workgroup dimension.
    ZeroDispatch { label: String },
    /// A mixed pass supports at most one input and one output texture.
    MixedTextureArity { label: String },
    /// Mixed storage bindings must start at slot 2 and remain contiguous.
    NonSequentialBindingSlot { label: String },
    /// A pass declares a resource as both read and write.
    ReadWriteAlias { label: String },
    /// A pass reads a resource before any pass writes it.
    ReadBeforeWrite { texture: TextureId },
    /// A pass reads a buffer before any pass writes it.
    ReadBeforeWriteBuffer { buffer: BufferId },
    /// An external operation reads a tensor before any operation writes it.
    ReadBeforeWriteTensor { tensor: TensorId },
    /// A buffer pass declares the same buffer as read and write.
    ReadWriteBufferAlias { label: String },
    /// A storage buffer does not declare the required usage.
    MissingBufferUsage {
        buffer: BufferId,
        required: BufferUsage,
    },
    /// A buffer binding range is outside its declaration.
    InvalidBufferRange(BufferRangeError),
    /// Two buffer bindings use the same shader slot.
    DuplicateBindingSlot { label: String, slot: u32 },
    /// A binding access mode is not represented in the pass read/write sets.
    BindingAccessMismatch {
        label: String,
        buffer: BufferId,
        access: Access,
    },
    /// A buffer upload exceeds the host address space.
    BufferUploadTooLarge { buffer: BufferId },
    /// A buffer upload has a different length than its declaration.
    BufferUploadLength {
        buffer: BufferId,
        expected: usize,
        actual: usize,
    },
    /// A persistent history resource is read-only inside a graph.
    HistoryWrite { texture: TextureId },
    /// A graph operation requires a texture format that the resource does not provide.
    UnsupportedTextureFormat { texture: TextureId },
    /// An upload size cannot be represented by the host allocation type.
    UploadTooLarge { texture: TextureId },
    /// An upload does not match the declared resource size.
    UploadLength {
        /// Destination texture.
        texture: TextureId,
        /// Required byte count.
        expected: usize,
        /// Supplied byte count.
        actual: usize,
    },
    /// A pass requires a texture usage flag that the resource did not declare.
    MissingTextureUsage {
        /// Texture that lacks the required usage.
        texture: TextureId,
        /// Usage required by the graph operation.
        required: TextureUsage,
    },
    /// A logical shader ID was registered with two different sources.
    ShaderSourceConflict { shader: ShaderId },
    /// A validated plan does not contain an upload for the requested texture.
    MissingUpload { texture: TextureId },
    /// A transient output has no upload or compute pass producing its contents.
    OutputNotProduced { texture: TextureId },
    /// A transient tensor output has no external operation producing its contents.
    TensorOutputNotProduced { tensor: TensorId },
    /// Pass dependencies form a cycle and cannot be scheduled.
    DependencyCycle,
}

impl fmt::Display for GraphError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDescriptor(error) => {
                write!(formatter, "invalid graph descriptor: {error}")
            }
            Self::InvalidTensorDescriptor(error) => {
                write!(formatter, "invalid graph tensor descriptor: {error}")
            }
            Self::ZeroCopy(error) => write!(formatter, "zero-copy validation failed: {error}"),
            Self::UnknownTexture { texture } => write!(formatter, "unknown texture {texture:?}"),
            Self::UnknownBuffer { buffer } => write!(formatter, "unknown buffer {buffer:?}"),
            Self::UnknownTensor { tensor } => write!(formatter, "unknown tensor {tensor:?}"),
            Self::EmptyTensorLabel => formatter.write_str("tensor label must not be empty"),
            Self::EmptyExternalPassLabel => {
                formatter.write_str("external inference pass label must not be empty")
            }
            Self::InvalidExternalOperation { label } => write!(
                formatter,
                "external inference pass {label:?} has no operation or runtime ABI identity"
            ),
            Self::MissingExternalInputs { label } => write!(
                formatter,
                "external inference pass {label:?} has no input bindings"
            ),
            Self::MissingExternalOutputs { label } => write!(
                formatter,
                "external inference pass {label:?} has no output bindings"
            ),
            Self::EmptyPreferredProviders { label } => write!(
                formatter,
                "external inference pass {label:?} has an empty preferred provider policy"
            ),
            Self::EmptyExternalBindingName { label } => write!(
                formatter,
                "external inference pass {label:?} has an empty tensor binding name"
            ),
            Self::DuplicateExternalBindingName { label, name } => write!(
                formatter,
                "external inference pass {label:?} binds name {name:?} more than once"
            ),
            Self::ExternalTensorDescriptorMismatch { label, tensor } => write!(
                formatter,
                "external inference pass {label:?} descriptor does not match tensor {tensor:?}"
            ),
            Self::ExternalTensorAlias { label, tensor } => write!(
                formatter,
                "external inference pass {label:?} binds tensor {tensor:?} more than once"
            ),
            Self::ZeroDispatch { label } => {
                write!(formatter, "pass {label:?} has a zero dispatch dimension")
            }
            Self::MixedTextureArity { label } => write!(
                formatter,
                "mixed pass {label:?} must have at most one input and one output texture"
            ),
            Self::NonSequentialBindingSlot { label } => write!(
                formatter,
                "mixed pass {label:?} storage bindings must be contiguous after texture bindings"
            ),
            Self::ReadWriteAlias { label } => write!(
                formatter,
                "pass {label:?} reads and writes the same texture"
            ),
            Self::ReadWriteBufferAlias { label } => write!(
                formatter,
                "buffer pass {label:?} reads and writes the same buffer"
            ),
            Self::ReadBeforeWrite { texture } => write!(
                formatter,
                "texture {texture:?} is read before it is written"
            ),
            Self::ReadBeforeWriteBuffer { buffer } => {
                write!(formatter, "buffer {buffer:?} is read before it is written")
            }
            Self::ReadBeforeWriteTensor { tensor } => {
                write!(formatter, "tensor {tensor:?} is read before it is written")
            }
            Self::DuplicateBindingSlot { label, slot } => write!(
                formatter,
                "buffer pass {label:?} declares binding slot {slot} more than once"
            ),
            Self::BindingAccessMismatch {
                label,
                buffer,
                access,
            } => write!(
                formatter,
                "buffer pass {label:?} declares {access:?} access for {buffer:?} inconsistently"
            ),
            Self::MissingBufferUsage { buffer, required } => write!(
                formatter,
                "buffer {buffer:?} does not declare required usage {required:?}"
            ),
            Self::InvalidBufferRange(error) => write!(formatter, "invalid buffer range: {error}"),
            Self::BufferUploadTooLarge { buffer } => {
                write!(
                    formatter,
                    "upload for buffer {buffer:?} exceeds host limits"
                )
            }
            Self::BufferUploadLength {
                buffer,
                expected,
                actual,
            } => write!(
                formatter,
                "upload for buffer {buffer:?} has {actual} bytes, expected {expected}"
            ),
            Self::HistoryWrite { texture } => {
                write!(
                    formatter,
                    "history texture {texture:?} cannot be written by a graph pass"
                )
            }
            Self::UnsupportedTextureFormat { texture } => write!(
                formatter,
                "texture {texture:?} has an unsupported format for this operation"
            ),
            Self::UploadTooLarge { texture } => {
                write!(
                    formatter,
                    "upload for texture {texture:?} exceeds host limits"
                )
            }
            Self::UploadLength {
                texture,
                expected,
                actual,
            } => write!(
                formatter,
                "upload for texture {texture:?} has {actual} bytes, expected {expected}"
            ),
            Self::MissingTextureUsage { texture, required } => write!(
                formatter,
                "texture {texture:?} does not declare required usage {required:?}"
            ),
            Self::ShaderSourceConflict { shader } => {
                write!(
                    formatter,
                    "shader {shader:?} was registered with conflicting sources"
                )
            }
            Self::MissingUpload { texture } => {
                write!(formatter, "plan has no upload for texture {texture:?}")
            }
            Self::OutputNotProduced { texture } => {
                write!(formatter, "transient output {texture:?} is never produced")
            }
            Self::TensorOutputNotProduced { tensor } => {
                write!(
                    formatter,
                    "transient tensor output {tensor:?} is never produced"
                )
            }
            Self::DependencyCycle => {
                formatter.write_str("render graph contains a dependency cycle")
            }
        }
    }
}

impl Error for GraphError {}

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
    GpuSubmitted { segment: usize },
    /// A boundary readback became available.
    StagingReadback { label: String },
    /// The external executor was invoked.
    ExternalInvoked { label: String },
    /// External outputs were made available to the next GPU segment.
    StagingUpload { label: String },
    /// All resources retained for an external pass were released.
    ResourcesRetired { label: String },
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
}

/// Successful segmented execution report.
pub type SegmentedExecution = SegmentedExecutionReport;

/// Result returned by a segmented host-staged execution.
pub type HostStagedExecution<BackendError, ExternalError> = Result<
    (SegmentedExecution, Vec<HostTensorPayload>),
    SegmentedExecutionError<BackendError, ExternalError>,
>;

/// Typed failure from either the selected backend or external executor.
#[derive(Debug)]
pub enum SegmentedExecutionError<BackendError, ExternalError> {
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
}

impl<BackendError: fmt::Display, ExternalError: fmt::Display> fmt::Display
    for SegmentedExecutionError<BackendError, ExternalError>
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Backend { source, .. } => {
                write!(formatter, "segmented backend execution failed: {source}")
            }
            Self::External { source, .. } => {
                write!(formatter, "external execution failed: {source}")
            }
        }
    }
}

impl<BackendError, ExternalError> Error for SegmentedExecutionError<BackendError, ExternalError>
where
    BackendError: Error + 'static,
    ExternalError: Error + 'static,
{
}

impl<BackendError, ExternalError> SegmentedExecutionError<BackendError, ExternalError> {
    /// Returns the final lifecycle state at the point of failure.
    pub const fn state(&self) -> ExternalExecutionState {
        match self {
            Self::Backend { report, .. } | Self::External { report, .. } => report.state,
        }
    }

    /// Returns the partial execution report.
    pub const fn report(&self) -> &SegmentedExecutionReport {
        match self {
            Self::Backend { report, .. } | Self::External { report, .. } => report,
        }
    }

    /// Returns whether the failure originated in the external executor.
    pub const fn is_external_failure(&self) -> bool {
        matches!(self, Self::External { .. })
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

    /// Begins encoding work for one semantic frame.
    fn begin_frame(&mut self, frame: &FrameDesc) -> Result<Self::Encoder, Self::Error>;

    /// Encodes a complete plan into the supplied encoder.
    fn execute_plan(
        &mut self,
        plan: &RenderPlan,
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

    /// Polls a submission without blocking the caller.
    pub fn poll_submission(
        &mut self,
        submission: &mut B::Submission,
    ) -> Result<SubmissionStatus, B::Error> {
        self.backend.poll_submission(submission)
    }
}

#[cfg(test)]
#[path = "gpu_tests.rs"]
mod tests;
