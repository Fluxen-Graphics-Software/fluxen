//! Backend-neutral render graph and execution contracts for Fluxen.
//!
//! This crate contains no concrete GPU API. Backend implementations own physical resources and
//! interpret the immutable plans produced here.

use std::{
    collections::{BTreeSet, HashMap, HashSet},
    error::Error,
    fmt,
    hash::{Hash, Hasher},
    sync::atomic::{AtomicU64, Ordering},
};

mod interop;
/// Deterministic execution tracing for graph and backend tests.
pub mod trace;

pub use interop::*;
pub use trace::TraceExternalExecutor;
pub use trace::{TraceBackend, TraceEncoder, TraceError, TraceEvent, TraceSubmission};

static NEXT_GRAPH_ID: AtomicU64 = AtomicU64::new(1);

/// A configured operation that can validate and attach itself to a render graph.
///
/// This protocol is intentionally separate from the stateful unary `EffectNode` contract. It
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

pub use fluxen_core::{
    AlphaMode, BorderPolicy, BufferDesc, BufferRange, BufferRangeError, BufferUsage, ColorMetadata,
    ColorSpace, DescriptorError, Extent, FrameDesc, ImageDesc, PixelFormat, ResourceDimension, Roi,
    ScalarType, TensorLayout, TextureDesc, TextureUsage, TileGrid, TileGridError, TileShape,
    TileWindow, Timestamp,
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureId {
    graph_id: u64,
    index: u32,
}

impl TextureId {
    /// Returns the stable numeric value of this graph-local identifier.
    pub const fn index(self) -> u32 {
        self.index
    }
}

impl Hash for TextureId {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
    }
}

/// A graph-local identifier for a logical byte-addressable buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferId {
    graph_id: u64,
    index: u32,
}

impl BufferId {
    /// Returns the stable numeric value of this graph-local identifier.
    pub const fn index(self) -> u32 {
        self.index
    }
}

impl Hash for BufferId {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
    }
}

/// A graph-local identifier for a logical tensor used by an external operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorId {
    graph_id: u64,
    index: u32,
}

impl TensorId {
    /// Returns the stable numeric value of this graph-local identifier.
    pub const fn index(self) -> u32 {
        self.index
    }

    /// Creates a graph-local identifier for contract tests and adapter registries.
    pub const fn from_raw(value: u32) -> Self {
        Self {
            graph_id: 0,
            index: value,
        }
    }
}

impl Hash for TensorId {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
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
    UnsupportedMemory {
        /// Requested tensor memory domain.
        memory: TensorMemory,
    },
    /// The byte payload does not match the descriptor.
    ByteLengthMismatch {
        /// Required payload byte length.
        expected: usize,
        /// Provided payload byte length.
        actual: usize,
    },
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
    UnsupportedScalar {
        /// Requested tensor scalar type.
        scalar: ScalarType,
    },
    /// G0 does not lower the selected layout.
    UnsupportedLayout {
        /// Declared tensor layout.
        layout: TensorLayout,
    },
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
    InvalidAlignment {
        /// Declared first-element alignment in bytes.
        alignment: usize,
    },
    /// The requested memory domain has no G0 lowering.
    UnsupportedMemory {
        /// Requested tensor memory domain.
        memory: TensorMemory,
    },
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassId {
    graph_id: u64,
    index: u32,
}

impl PassId {
    /// Returns the stable numeric value of this graph-local identifier.
    pub const fn index(self) -> u32 {
        self.index
    }
}

impl Hash for PassId {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
    }
}

/// An opaque graph-local identity for one typed, frame-varying parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphParameterId {
    graph_id: u64,
    index: u32,
}

impl Hash for GraphParameterId {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.graph_id.hash(state);
        self.index.hash(state);
    }
}

/// The value shape accepted by a graph parameter slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GraphParameterType {
    /// One 32-bit floating-point value.
    F32,
    /// Two 32-bit floating-point values.
    F32x2,
    /// Three 32-bit floating-point values.
    F32x3,
    /// Four 32-bit floating-point values.
    F32x4,
}

/// A typed floating-point value supplied for one graph parameter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GraphParameterValue {
    /// One 32-bit floating-point value.
    F32(f32),
    /// Two 32-bit floating-point values.
    F32x2([f32; 2]),
    /// Three 32-bit floating-point values.
    F32x3([f32; 3]),
    /// Four 32-bit floating-point values.
    F32x4([f32; 4]),
}

impl GraphParameterValue {
    fn value_type(self) -> GraphParameterType {
        match self {
            Self::F32(_) => GraphParameterType::F32,
            Self::F32x2(_) => GraphParameterType::F32x2,
            Self::F32x3(_) => GraphParameterType::F32x3,
            Self::F32x4(_) => GraphParameterType::F32x4,
        }
    }

    fn finite_components(self) -> bool {
        match self {
            Self::F32(value) => value.is_finite(),
            Self::F32x2(values) => values.into_iter().all(f32::is_finite),
            Self::F32x3(values) => values.into_iter().all(f32::is_finite),
            Self::F32x4(values) => values.into_iter().all(f32::is_finite),
        }
    }
}

/// One typed value update for a graph-local parameter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraphParameterUpdate {
    /// Graph-local parameter to update.
    pub id: GraphParameterId,
    /// Value to apply to this submission.
    pub value: GraphParameterValue,
}

impl GraphParameterUpdate {
    /// Creates an update for one graph parameter.
    pub const fn new(id: GraphParameterId, value: GraphParameterValue) -> Self {
        Self { id, value }
    }
}

/// Immutable parameter values owned by one graph submission.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GraphParameterSnapshot {
    updates: Vec<GraphParameterUpdate>,
}

impl GraphParameterSnapshot {
    /// Creates a snapshot and rejects duplicate parameter identities.
    pub fn try_new(updates: Vec<GraphParameterUpdate>) -> Result<Self, GraphParameterError> {
        let mut seen = HashSet::with_capacity(updates.len());
        for update in &updates {
            if !seen.insert(update.id) {
                return Err(GraphParameterError::DuplicateUpdate { id: update.id });
            }
        }
        Ok(Self { updates })
    }

    /// Creates an empty snapshot, which preserves each pass's graph-declared defaults.
    pub const fn empty() -> Self {
        Self {
            updates: Vec::new(),
        }
    }

    /// Returns whether this snapshot contains no per-submission changes.
    pub fn is_empty(&self) -> bool {
        self.updates.is_empty()
    }

    /// Returns the immutable updates in this snapshot.
    pub fn updates(&self) -> &[GraphParameterUpdate] {
        &self.updates
    }
}

/// A typed fixed-layout parameter slot declared by a graph node.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct GraphParameterSlot {
    /// Opaque graph-local identity used in snapshots.
    pub id: GraphParameterId,
    /// Semantic name used for diagnostics and document binding.
    pub name: String,
    /// Executable pass that owns this byte range.
    pub pass: PassId,
    /// Byte offset in the owning pass's uniform payload.
    pub byte_offset: usize,
    /// Declared value shape.
    pub value_type: GraphParameterType,
    /// Unit associated with this value, such as `stops`.
    pub unit: String,
    minimum_bits: u32,
    maximum_bits: u32,
}

/// Application-facing description of a parameter reachable from a graph output.
pub type GraphParameterDescriptor = GraphParameterSlot;

impl GraphParameterSlot {
    /// Returns the inclusive minimum accepted value for an F32 slot.
    pub fn minimum(&self) -> f32 {
        f32::from_bits(self.minimum_bits)
    }

    /// Returns the inclusive maximum accepted value for an F32 slot.
    pub fn maximum(&self) -> f32 {
        f32::from_bits(self.maximum_bits)
    }

    fn accepts(&self, value: GraphParameterValue) -> Result<f32, GraphParameterError> {
        if value.value_type() != self.value_type {
            return Err(GraphParameterError::WrongValueType {
                id: self.id,
                expected: self.value_type,
                actual: value.value_type(),
            });
        }
        if !value.finite_components() {
            return Err(GraphParameterError::NonFiniteValue { id: self.id });
        }
        let GraphParameterValue::F32(value) = value else {
            return Err(GraphParameterError::UnsupportedValueShape {
                id: self.id,
                value_type: value.value_type(),
            });
        };
        let minimum = self.minimum();
        let maximum = self.maximum();
        if !(minimum..=maximum).contains(&value) {
            return Err(GraphParameterError::OutOfRange {
                id: self.id,
                value,
                minimum,
                maximum,
            });
        }
        Ok(value)
    }
}

/// A typed parameter-schema or snapshot validation failure.
#[derive(Clone, Debug, PartialEq)]
pub enum GraphParameterError {
    /// A semantic parameter name is empty.
    EmptyName,
    /// A snapshot contains the same graph-local parameter more than once.
    DuplicateUpdate {
        /// Graph-local parameter identifier.
        id: GraphParameterId,
    },
    /// The selected parameter belongs to a different graph generation.
    ForeignGraph {
        /// Graph-local parameter identifier.
        id: GraphParameterId,
    },
    /// The selected pass belongs to another graph.
    ForeignGraphParameterPass {
        /// Identifier of the affected pass.
        pass: PassId,
    },
    /// No matching parameter declaration exists in the plan.
    UnknownParameter {
        /// Graph-local parameter identifier.
        id: GraphParameterId,
    },
    /// The update's value shape differs from the declaration.
    WrongValueType {
        /// Graph-local parameter identifier.
        id: GraphParameterId,
        /// Required parameter value type.
        expected: GraphParameterType,
        /// Provided parameter value type.
        actual: GraphParameterType,
    },
    /// A declared shape is not yet supported by the runtime encoding.
    UnsupportedValueShape {
        /// Graph-local parameter identifier.
        id: GraphParameterId,
        /// Declared parameter value shape.
        value_type: GraphParameterType,
    },
    /// An updated numeric component is not finite.
    NonFiniteValue {
        /// Graph-local parameter identifier.
        id: GraphParameterId,
    },
    /// An updated scalar is outside its inclusive declared range.
    OutOfRange {
        /// Graph-local parameter identifier.
        id: GraphParameterId,
        /// Parameter value being validated.
        value: f32,
        /// Lower endpoint of the declared range.
        minimum: f32,
        /// Upper endpoint of the declared range.
        maximum: f32,
    },
    /// A parameter range declaration has invalid endpoints.
    InvalidRange {
        /// Lower endpoint of the declared range.
        minimum: f32,
        /// Upper endpoint of the declared range.
        maximum: f32,
    },
    /// The pass's initial value is not finite.
    NonFiniteDefault {
        /// Identifier of the affected pass.
        pass: PassId,
        /// Byte offset of the parameter slot.
        byte_offset: usize,
    },
    /// The pass's initial value falls outside the declared range.
    DefaultOutOfRange {
        /// Identifier of the affected pass.
        pass: PassId,
        /// Byte offset of the parameter slot.
        byte_offset: usize,
        /// Parameter value being validated.
        value: f32,
        /// Lower endpoint of the declared range.
        minimum: f32,
        /// Upper endpoint of the declared range.
        maximum: f32,
    },
    /// A slot does not point at a compute pass in this graph.
    InvalidPass {
        /// Identifier of the affected pass.
        pass: PassId,
    },
    /// A dynamic slot must be aligned to a four-byte F32 boundary.
    MisalignedSlot {
        /// Byte offset of the parameter slot.
        byte_offset: usize,
    },
    /// The slot extends beyond its pass's parameter payload.
    SlotOutOfBounds {
        /// Identifier of the affected pass.
        pass: PassId,
        /// Byte offset of the parameter slot.
        byte_offset: usize,
        /// Length of the pass parameter payload in bytes.
        parameter_bytes: usize,
    },
    /// Two declared slots overlap in the same pass payload.
    OverlappingSlots {
        /// Identifier of the affected pass.
        pass: PassId,
        /// First parameter identifier in the comparison.
        first: GraphParameterId,
        /// Second parameter identifier in the comparison.
        second: GraphParameterId,
    },
}

impl fmt::Display for GraphParameterError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyName => formatter.write_str("parameter name must not be empty"),
            Self::DuplicateUpdate { id } => {
                write!(formatter, "parameter {id:?} is updated more than once")
            }
            Self::ForeignGraph { id } => {
                write!(formatter, "parameter {id:?} belongs to another graph")
            }
            Self::ForeignGraphParameterPass { pass } => {
                write!(formatter, "pass {pass:?} belongs to another graph")
            }
            Self::UnknownParameter { id } => {
                write!(formatter, "parameter {id:?} is not declared in this plan")
            }
            Self::WrongValueType {
                id,
                expected,
                actual,
            } => write!(
                formatter,
                "parameter {id:?} expects {expected:?}, got {actual:?}"
            ),
            Self::UnsupportedValueShape { id, value_type } => write!(
                formatter,
                "parameter {id:?} does not support value shape {value_type:?}"
            ),
            Self::NonFiniteValue { id } => write!(formatter, "parameter {id:?} must be finite"),
            Self::OutOfRange {
                id,
                value,
                minimum,
                maximum,
            } => write!(
                formatter,
                "parameter {id:?} value {value} is outside [{minimum}, {maximum}]"
            ),
            Self::InvalidRange { minimum, maximum } => write!(
                formatter,
                "parameter range [{minimum}, {maximum}] is invalid"
            ),
            Self::NonFiniteDefault { pass, byte_offset } => write!(
                formatter,
                "default parameter value at byte {byte_offset} in pass {pass:?} must be finite"
            ),
            Self::DefaultOutOfRange {
                pass,
                byte_offset,
                value,
                minimum,
                maximum,
            } => write!(
                formatter,
                "default parameter value {value} at byte {byte_offset} in pass {pass:?} is outside [{minimum}, {maximum}]"
            ),
            Self::InvalidPass { pass } => write!(
                formatter,
                "pass {pass:?} cannot own a dynamic F32 parameter"
            ),
            Self::MisalignedSlot { byte_offset } => write!(
                formatter,
                "parameter byte offset {byte_offset} is not four-byte aligned"
            ),
            Self::SlotOutOfBounds {
                pass,
                byte_offset,
                parameter_bytes,
            } => write!(
                formatter,
                "parameter slot at byte {byte_offset} exceeds {parameter_bytes}-byte payload for pass {pass:?}"
            ),
            Self::OverlappingSlots {
                pass,
                first,
                second,
            } => write!(
                formatter,
                "parameter slots {first:?} and {second:?} overlap on pass {pass:?}"
            ),
        }
    }
}

impl Error for GraphParameterError {}

/// Stable identity of one ordered execution step in a render plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepId {
    graph_id: u64,
    index: u32,
}

impl Hash for StepId {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
    }
}

impl StepId {
    /// Returns the stable graph-local index of this step.
    pub const fn index(self) -> u32 {
        self.index
    }
}

/// One ordered operation in the canonical render-plan execution view.
///
/// The compatibility [`RenderPlan::passes`] view contains only ordinary passes. Executors that
/// need to preserve image/tensor boundaries must consume [`RenderPlan::steps`] instead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanStep {
    /// An ordinary graph pass with both its execution-step and legacy pass identity.
    Pass {
        /// Stable identity in the complete ordered plan.
        id: StepId,
        /// Compatibility identity used by output bindings and existing pass APIs.
        pass_id: PassId,
        /// Neutral operation to execute.
        pass: Pass,
    },
    /// An explicit image/tensor boundary in the ordered plan.
    TensorConversion {
        /// Stable identity in the complete ordered plan.
        id: StepId,
        /// Conversion declaration and its copy policy.
        conversion: TensorConversionPass,
    },
}

impl PlanStep {
    /// Returns the complete-plan identity of this step.
    pub const fn id(&self) -> StepId {
        match self {
            Self::Pass { id, .. } | Self::TensorConversion { id, .. } => *id,
        }
    }

    /// Returns the legacy pass identity when this is an ordinary pass.
    pub const fn pass_id(&self) -> Option<PassId> {
        match self {
            Self::Pass { pass_id, .. } => Some(*pass_id),
            Self::TensorConversion { .. } => None,
        }
    }
}

/// A runtime-controlled region that is replayed while its GPU-written status word equals one.
/// Zero indicates successful convergence; values greater than one are terminal algorithm errors
/// surfaced by `GraphSession` as a typed runtime-status error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeRepeatRegion {
    /// Passes that initialize the first status and label snapshot before any continuation.
    pub initial_passes: Vec<PassId>,
    /// Ordered pass identities that form one repeatable chunk.
    pub passes: Vec<PassId>,
    /// Buffer containing the four-byte status word (`0` success, `1` continue, `>1` failure).
    pub condition_buffer: BufferId,
    /// Byte offset of the four-byte continuation word.
    pub condition_offset: u64,
    /// Number of algorithm rounds represented by one chunk.
    pub rounds_per_chunk: u32,
    /// Maximum repeat chunks encoded in one submission before checking the condition word.
    pub chunks_per_submission: u32,
    /// Maximum additional chunks after the initial graph execution.
    pub maximum_repeats: u64,
}

/// Selects one logical graph resource as an execution output.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum OutputResource {
    /// A texture produced by the graph or supplied as an external input.
    Texture(TextureId),
    /// A storage buffer produced by the graph or supplied as an external input.
    Buffer(BufferId),
    /// A tensor produced by an external operation or conversion boundary.
    Tensor(TensorId),
    /// A named output of one external operation.
    External(ExternalOutputId),
}

/// Selects a named external output for a graph result.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ExternalOutputId {
    /// External pass that owns the output binding.
    pub pass: PassId,
    /// Provider-facing output binding name.
    pub name: String,
    /// Tensor resource bound to the output.
    pub tensor: TensorId,
}

/// Associates an application-facing name with a graph output resource.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OutputBinding {
    /// Stable name used by a session or host to retrieve the result.
    pub name: String,
    /// Logical resource selected as the result.
    pub resource: OutputResource,
    /// Optional byte range when reading a storage-buffer output.
    pub buffer_range: Option<BufferRange>,
}

impl OutputBinding {
    /// Creates a named output binding.
    pub fn new(name: impl Into<String>, resource: OutputResource) -> Self {
        Self {
            name: name.into(),
            resource,
            buffer_range: None,
        }
    }

    /// Limits a storage-buffer output readback to a validated range.
    pub fn with_buffer_range(mut self, range: BufferRange) -> Self {
        self.buffer_range = Some(range);
        self
    }
}

/// A typed resource that enters a graph under a stable application-facing name.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum InputResource {
    /// A logical texture input.
    Texture(TextureId),
    /// A logical storage-buffer input.
    Buffer(BufferId),
    /// A logical tensor input.
    Tensor(TensorId),
}

/// Associates an application-facing name with a graph input resource.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct InputBinding {
    /// Stable name used by a session or host to provide the input.
    pub name: String,
    /// Typed logical resource selected as the input.
    pub resource: InputResource,
}

impl InputBinding {
    /// Creates a named input binding.
    pub fn new(name: impl Into<String>, resource: InputResource) -> Self {
        Self {
            name: name.into(),
            resource,
        }
    }
}

/// Deterministic validation failures for named graph inputs and outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphBindingError {
    /// A binding name is empty.
    EmptyName,
    /// Two bindings use the same name.
    DuplicateName {
        /// Name associated with the binding or plane.
        name: String,
    },
    /// A byte range was attached to a non-buffer output.
    BufferRangeRequiresBuffer,
}

impl fmt::Display for GraphBindingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyName => formatter.write_str("graph binding name must not be empty"),
            Self::DuplicateName { name } => {
                write!(formatter, "graph binding name {name:?} is duplicated")
            }
            Self::BufferRangeRequiresBuffer => {
                formatter.write_str("an output byte range requires a storage-buffer resource")
            }
        }
    }
}

impl Error for GraphBindingError {}

/// Ordered, typed graph inputs.
///
/// Bindings are stored in insertion order. This order is part of the contract and is never
/// derived from a hash map, so hosts can serialize or bind inputs deterministically.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GraphInputs {
    bindings: Vec<InputBinding>,
}

impl GraphInputs {
    /// Validates and creates an ordered input set.
    pub fn try_new(bindings: Vec<InputBinding>) -> Result<Self, GraphBindingError> {
        validate_binding_names(bindings.iter().map(|binding| binding.name.as_str()))?;
        Ok(Self { bindings })
    }

    /// Returns input bindings in their stable application-defined order.
    pub fn bindings(&self) -> &[InputBinding] {
        &self.bindings
    }

    /// Consumes the set and returns bindings in their stable order.
    pub fn into_bindings(self) -> Vec<InputBinding> {
        self.bindings
    }
}

/// Ordered, typed graph outputs.
///
/// Bindings are stored in insertion order. This order is part of the contract and is never
/// derived from a hash map, so readback batches can preserve deterministic names and resource
/// kinds without runtime type erasure.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GraphOutputs {
    bindings: Vec<OutputBinding>,
}

impl GraphOutputs {
    /// Validates and creates an ordered output set.
    pub fn try_new(bindings: Vec<OutputBinding>) -> Result<Self, GraphBindingError> {
        validate_binding_names(bindings.iter().map(|binding| binding.name.as_str()))?;
        if bindings.iter().any(|binding| {
            binding.buffer_range.is_some() && !matches!(binding.resource, OutputResource::Buffer(_))
        }) {
            return Err(GraphBindingError::BufferRangeRequiresBuffer);
        }
        Ok(Self { bindings })
    }

    /// Returns output bindings in their stable application-defined order.
    pub fn bindings(&self) -> &[OutputBinding] {
        &self.bindings
    }

    /// Consumes the set and returns bindings in their stable order.
    pub fn into_bindings(self) -> Vec<OutputBinding> {
        self.bindings
    }
}

/// A named reference to one scalar texture resource in a render graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NamedPlane {
    /// Exact, case-sensitive plane name.
    pub name: String,
    /// Existing graph texture that stores this plane.
    pub texture: TextureId,
}

impl NamedPlane {
    /// Creates a named reference to an existing graph texture.
    pub fn new(name: impl Into<String>, texture: TextureId) -> Self {
        Self {
            name: name.into(),
            texture,
        }
    }
}

/// Ordered collection of named scalar texture resources from one render graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NamedPlaneSet {
    graph_id: u64,
    extent: Extent,
    planes: Vec<NamedPlane>,
}

impl NamedPlaneSet {
    /// Validates and stores an ordered set of scalar planes declared by `graph`.
    pub fn try_new(graph: &RenderGraph, planes: Vec<NamedPlane>) -> Result<Self, PlaneSetError> {
        if planes.is_empty() {
            return Err(PlaneSetError::EmptySet);
        }

        let mut names = HashSet::with_capacity(planes.len());
        let mut common_extent = None;

        for plane in &planes {
            if plane.name.is_empty() {
                return Err(PlaneSetError::EmptyName);
            }
            if !names.insert(plane.name.as_str()) {
                return Err(PlaneSetError::DuplicateName {
                    name: plane.name.clone(),
                });
            }

            let Some(descriptor) = graph.texture_desc(plane.texture) else {
                return Err(PlaneSetError::UnknownTexture {
                    texture: plane.texture,
                });
            };
            if descriptor.dimension != ResourceDimension::D2 {
                return Err(PlaneSetError::UnsupportedDimension {
                    actual: descriptor.dimension,
                });
            }
            if descriptor.mip_levels != 1 || descriptor.array_layers != 1 {
                return Err(PlaneSetError::UnsupportedTopology {
                    mip_levels: descriptor.mip_levels,
                    array_layers: descriptor.array_layers,
                });
            }
            if !matches!(
                descriptor.format,
                PixelFormat::R16Float | PixelFormat::R32Float
            ) {
                return Err(PlaneSetError::UnsupportedFormat {
                    format: descriptor.format,
                });
            }
            if let Some(expected) = common_extent {
                if descriptor.extent != expected {
                    return Err(PlaneSetError::ExtentMismatch {
                        expected,
                        actual: descriptor.extent,
                    });
                }
            } else {
                common_extent = Some(descriptor.extent);
            }
        }

        Ok(Self {
            graph_id: graph.graph_id,
            extent: common_extent.expect("nonempty plane set has an extent"),
            planes,
        })
    }

    /// Returns the common two-dimensional extent of every plane.
    pub const fn extent(&self) -> Extent {
        self.extent
    }

    /// Returns planes in their stable insertion order.
    pub fn planes(&self) -> &[NamedPlane] {
        &self.planes
    }

    /// Selects one plane by its exact, case-sensitive name.
    pub fn select(&self, name: &str) -> Result<&NamedPlane, PlaneSetError> {
        self.planes
            .iter()
            .find(|plane| plane.name == name)
            .ok_or_else(|| PlaneSetError::MissingName {
                name: name.to_owned(),
            })
    }

    /// Merges sets in caller order while preserving each set's plane order.
    pub fn merge(sets: impl IntoIterator<Item = NamedPlaneSet>) -> Result<Self, PlaneSetError> {
        let mut sets = sets.into_iter();
        let Some(first) = sets.next() else {
            return Err(PlaneSetError::EmptySet);
        };

        let graph_id = first.graph_id;
        let extent = first.extent;
        let mut planes = first.planes;
        let mut names = HashSet::with_capacity(planes.len());
        for plane in &planes {
            names.insert(plane.name.clone());
        }

        for set in sets {
            if set.graph_id != graph_id {
                return Err(PlaneSetError::DifferentGraphs);
            }
            if set.extent != extent {
                return Err(PlaneSetError::ExtentMismatch {
                    expected: extent,
                    actual: set.extent,
                });
            }
            for plane in &set.planes {
                if !names.insert(plane.name.clone()) {
                    return Err(PlaneSetError::DuplicateName {
                        name: plane.name.clone(),
                    });
                }
            }
            planes.extend(set.planes);
        }

        Ok(Self {
            graph_id,
            extent,
            planes,
        })
    }

    /// Maps each plane to a named ordinary graph output without copying its pixels.
    pub fn graph_outputs(&self) -> Result<GraphOutputs, PlaneSetError> {
        GraphOutputs::try_new(
            self.planes
                .iter()
                .map(|plane| {
                    OutputBinding::new(plane.name.clone(), OutputResource::Texture(plane.texture))
                })
                .collect(),
        )
        .map_err(PlaneSetError::GraphOutputs)
    }
}

/// Validation failures for named scalar plane sets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlaneSetError {
    /// A plane set must contain at least one plane.
    EmptySet,
    /// A plane name is empty.
    EmptyName,
    /// A plane name occurs more than once.
    DuplicateName {
        /// Name associated with the binding or plane.
        name: String,
    },
    /// The requested exact plane name is not present.
    MissingName {
        /// Name associated with the binding or plane.
        name: String,
    },
    /// A texture does not belong to the graph used to construct the set.
    UnknownTexture {
        /// Identifier of the affected texture.
        texture: TextureId,
    },
    /// A texture format is not a scalar floating-point plane format.
    UnsupportedFormat {
        /// Pixel format declared by the texture.
        format: PixelFormat,
    },
    /// A texture is not two-dimensional.
    UnsupportedDimension {
        /// Declared resource dimensionality.
        actual: ResourceDimension,
    },
    /// A scalar plane must contain exactly one mip and one array layer.
    UnsupportedTopology {
        /// Number of declared texture mip levels.
        mip_levels: u32,
        /// Number of declared texture array layers.
        array_layers: u32,
    },
    /// Plane extents do not match.
    ExtentMismatch {
        /// Required extent.
        expected: Extent,
        /// Provided extent.
        actual: Extent,
    },
    /// Sets from different graphs cannot be merged.
    DifferentGraphs,
    /// Existing graph output validation rejected the generated bindings.
    GraphOutputs(GraphBindingError),
}

impl fmt::Display for PlaneSetError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySet => formatter.write_str("a named plane set must not be empty"),
            Self::EmptyName => formatter.write_str("plane name must not be empty"),
            Self::DuplicateName { name } => write!(formatter, "plane name {name:?} is duplicated"),
            Self::MissingName { name } => write!(formatter, "plane name {name:?} was not found"),
            Self::UnknownTexture { texture } => {
                write!(
                    formatter,
                    "texture {:?} does not belong to this graph",
                    texture.index()
                )
            }
            Self::UnsupportedFormat { format } => {
                write!(
                    formatter,
                    "texture format {format:?} is not a scalar plane format"
                )
            }
            Self::UnsupportedDimension { actual } => {
                write!(
                    formatter,
                    "texture dimension {actual:?} is not two-dimensional"
                )
            }
            Self::UnsupportedTopology {
                mip_levels,
                array_layers,
            } => write!(
                formatter,
                "scalar plane requires one mip and one array layer, got {mip_levels} mip levels and {array_layers} layers"
            ),
            Self::ExtentMismatch { expected, actual } => {
                write!(
                    formatter,
                    "plane extent {actual:?} does not match {expected:?}"
                )
            }
            Self::DifferentGraphs => formatter.write_str("plane sets belong to different graphs"),
            Self::GraphOutputs(error) => {
                write!(formatter, "invalid graph output bindings: {error}")
            }
        }
    }
}

impl Error for PlaneSetError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::GraphOutputs(error) => Some(error),
            _ => None,
        }
    }
}

fn validate_binding_names<'a>(
    names: impl IntoIterator<Item = &'a str>,
) -> Result<(), GraphBindingError> {
    let mut seen = HashSet::new();
    for name in names {
        if name.is_empty() {
            return Err(GraphBindingError::EmptyName);
        }
        if !seen.insert(name) {
            return Err(GraphBindingError::DuplicateName {
                name: name.to_owned(),
            });
        }
    }
    Ok(())
}

/// Typed validation failures for named graph output bindings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutputBindingError {
    /// A result name is empty.
    EmptyName,
    /// Two result bindings use the same name.
    DuplicateName {
        /// Name associated with the binding or plane.
        name: String,
    },
    /// The selected texture does not belong to the plan's graph.
    UnknownTexture {
        /// Identifier of the affected texture.
        texture: TextureId,
    },
    /// The selected buffer does not belong to the plan's graph.
    UnknownBuffer {
        /// Identifier of the affected buffer.
        buffer: BufferId,
    },
    /// The selected tensor does not belong to the plan's graph.
    UnknownTensor {
        /// Identifier of the affected tensor.
        tensor: TensorId,
    },
    /// The selected texture has no producer and is not external.
    TextureNotProduced {
        /// Identifier of the affected texture.
        texture: TextureId,
    },
    /// The selected buffer has no producer and is not external.
    BufferNotProduced {
        /// Identifier of the affected buffer.
        buffer: BufferId,
    },
    /// The selected tensor has no producer and is not external.
    TensorNotProduced {
        /// Identifier of the affected tensor.
        tensor: TensorId,
    },
    /// The selected external pass does not belong to the plan's graph.
    UnknownExternalPass {
        /// Identifier of the affected pass.
        pass: PassId,
    },
    /// The selected external output name and tensor do not match the pass.
    ExternalOutputNotFound {
        /// Identifier of the affected pass.
        pass: PassId,
        /// Name associated with the binding or plane.
        name: String,
        /// Identifier of the affected tensor.
        tensor: TensorId,
    },
}

impl fmt::Display for OutputBindingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyName => formatter.write_str("output binding name must not be empty"),
            Self::DuplicateName { name } => {
                write!(formatter, "output binding name {name:?} is duplicated")
            }
            Self::UnknownTexture { texture } => {
                write!(formatter, "unknown output texture {texture:?}")
            }
            Self::UnknownBuffer { buffer } => write!(formatter, "unknown output buffer {buffer:?}"),
            Self::UnknownTensor { tensor } => write!(formatter, "unknown output tensor {tensor:?}"),
            Self::TextureNotProduced { texture } => {
                write!(formatter, "output texture {texture:?} is not produced")
            }
            Self::BufferNotProduced { buffer } => {
                write!(formatter, "output buffer {buffer:?} is not produced")
            }
            Self::TensorNotProduced { tensor } => {
                write!(formatter, "output tensor {tensor:?} is not produced")
            }
            Self::UnknownExternalPass { pass } => {
                write!(formatter, "unknown external output pass {pass:?}")
            }
            Self::ExternalOutputNotFound { pass, name, tensor } => write!(
                formatter,
                "external output {name:?} for pass {pass:?} does not select tensor {tensor:?}"
            ),
        }
    }
}

impl Error for OutputBindingError {}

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

/// Semantic operation supported by the portable pointwise fusion contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PointwiseOperation {
    /// Adds an exposure value in stops to RGB channels.
    Exposure,
    /// Applies a power-law gamma transfer to RGB channels.
    Gamma,
    /// Remaps RGB values between input and output levels.
    Levels,
    /// Applies a 4x4 color matrix to the pixel channels.
    ColorMatrix,
    /// Clamps RGB values to a declared minimum and maximum.
    Clamp,
    /// Applies a declared transfer function to RGB channels.
    TransferFunction,
}

/// Alpha-channel semantics declared by a pointwise operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PointwiseAlphaBehavior {
    /// The operation leaves alpha bit-for-bit unchanged.
    Preserve,
    /// The operation deliberately transforms alpha as part of its contract.
    Transform,
}

/// Numeric domain in which a pointwise operation is evaluated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PointwiseNumericDomain {
    /// Encoded transfer-function values.
    Encoded,
    /// Linear-light values.
    Linear,
    /// Scene-linear high-dynamic-range values.
    SceneLinear,
}

/// Arithmetic precision promised by a pointwise operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PointwisePrecision {
    /// Use the backend-native arithmetic precision.
    Native,
    /// Require half precision arithmetic.
    F16,
    /// Require single precision arithmetic.
    F32,
}

/// Backend-neutral semantic metadata for one pointwise shader.
///
/// Fusion uses this contract rather than parsing or concatenating WGSL. A shader without this
/// metadata is a barrier, even when its identifier happens to resemble a built-in operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PointwiseSemantics {
    /// Semantic operation implemented by the shader.
    pub operation: PointwiseOperation,
    /// Bit mask of source channels read by the operation (`0b1111` is RGBA).
    pub source_channels: u8,
    /// Bit mask of destination channels written by the operation.
    pub destination_channels: u8,
    /// Alpha behavior that must remain stable across a fused chain.
    pub alpha_behavior: PointwiseAlphaBehavior,
    /// Numeric domain required by the operation.
    pub numeric_domain: PointwiseNumericDomain,
    /// Arithmetic precision required by the operation.
    pub precision: PointwisePrecision,
    /// Number of bytes consumed from this operation's parameter block.
    pub parameter_size: usize,
    /// Number of auxiliary resources sampled or written by the operation.
    pub auxiliary_resources: usize,
    /// Whether the operation has externally observable side effects.
    pub side_effects: bool,
    /// Explicit semantic barrier, even if the operation is otherwise pointwise.
    pub barrier: bool,
}

impl PointwiseSemantics {
    /// Creates the standard RGB-preserving semantics for a built-in operation.
    pub const fn for_operation(operation: PointwiseOperation) -> Self {
        let parameter_size = match operation {
            PointwiseOperation::Levels => 32,
            PointwiseOperation::ColorMatrix => 64,
            PointwiseOperation::Exposure
            | PointwiseOperation::Gamma
            | PointwiseOperation::Clamp
            | PointwiseOperation::TransferFunction => 16,
        };
        Self {
            operation,
            source_channels: 0b0111,
            destination_channels: 0b0111,
            alpha_behavior: PointwiseAlphaBehavior::Preserve,
            numeric_domain: PointwiseNumericDomain::SceneLinear,
            precision: PointwisePrecision::F32,
            parameter_size,
            auxiliary_resources: 0,
            side_effects: false,
            barrier: false,
        }
    }

    /// Changes the alpha behavior declared by the operation.
    pub const fn with_alpha_behavior(mut self, alpha_behavior: PointwiseAlphaBehavior) -> Self {
        self.alpha_behavior = alpha_behavior;
        self
    }

    /// Changes the parameter block size used by the standard semantic ABI.
    pub const fn with_parameter_size(mut self, parameter_size: usize) -> Self {
        self.parameter_size = parameter_size;
        self
    }

    /// Marks the operation as an explicit fusion barrier.
    pub const fn with_barrier(mut self, barrier: bool) -> Self {
        self.barrier = barrier;
        self
    }

    /// Changes the declared arithmetic precision.
    pub const fn with_precision(mut self, precision: PointwisePrecision) -> Self {
        self.precision = precision;
        self
    }

    /// Changes the declared numeric domain.
    pub const fn with_numeric_domain(mut self, numeric_domain: PointwiseNumericDomain) -> Self {
        self.numeric_domain = numeric_domain;
        self
    }

    /// Evaluates this semantic operation against one normalized RGBA pixel.
    ///
    /// The evaluator is a deterministic CPU reference for semantic fusion tests. It does not
    /// parse or execute the registered WGSL source.
    pub fn evaluate(
        self,
        pixel: [f32; 4],
        parameters: &[u8],
    ) -> Result<[f32; 4], PointwiseEvaluationError> {
        let mut result = self.operation.evaluate(pixel, parameters)?;
        if self.alpha_behavior == PointwiseAlphaBehavior::Preserve {
            result[3] = pixel[3];
        }
        Ok(result)
    }
}

/// Typed failures from the semantic pointwise CPU reference evaluator.
#[derive(Clone, Debug, PartialEq)]
pub enum PointwiseEvaluationError {
    /// The operation parameter block is shorter than its semantic ABI requires.
    ParameterLength {
        /// Required parameter payload byte length.
        expected: usize,
        /// Provided parameter payload byte length.
        actual: usize,
    },
    /// A parameter contains a non-finite value or an invalid divisor.
    InvalidParameter {
        /// Pointwise operation whose parameters were evaluated.
        operation: PointwiseOperation,
    },
}

impl fmt::Display for PointwiseEvaluationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ParameterLength { expected, actual } => write!(
                formatter,
                "pointwise parameter block has {actual} bytes, expected at least {expected}"
            ),
            Self::InvalidParameter { operation } => {
                write!(
                    formatter,
                    "invalid parameters for pointwise operation {operation:?}"
                )
            }
        }
    }
}

impl Error for PointwiseEvaluationError {}

impl PointwiseOperation {
    /// Evaluates the operation on a normalized RGBA pixel without applying alpha policy.
    pub fn evaluate(
        self,
        pixel: [f32; 4],
        parameters: &[u8],
    ) -> Result<[f32; 4], PointwiseEvaluationError> {
        let required = self.parameter_size();
        if parameters.len() < required {
            return Err(PointwiseEvaluationError::ParameterLength {
                expected: required,
                actual: parameters.len(),
            });
        }
        let read = |index: usize| {
            let offset = index * std::mem::size_of::<f32>();
            let bytes = parameters.get(offset..offset + 4).ok_or(
                PointwiseEvaluationError::ParameterLength {
                    expected: required,
                    actual: parameters.len(),
                },
            )?;
            Ok(f32::from_le_bytes(
                bytes.try_into().expect("four-byte float"),
            ))
        };
        let mut result = pixel;
        match self {
            Self::Exposure => {
                let exposure = read(0)?;
                if !exposure.is_finite() {
                    return Err(PointwiseEvaluationError::InvalidParameter { operation: self });
                }
                let scale = 2.0_f32.powf(exposure);
                for channel in &mut result[..3] {
                    *channel = (*channel * scale).max(0.0);
                }
            }
            Self::Gamma => {
                let gamma = read(0)?;
                if !gamma.is_finite() || gamma == 0.0 {
                    return Err(PointwiseEvaluationError::InvalidParameter { operation: self });
                }
                for channel in &mut result[..3] {
                    *channel = channel.max(0.0).powf(1.0 / gamma);
                }
            }
            Self::Levels => {
                let black = read(0)?;
                let white = read(1)?;
                let gamma = read(2)?;
                let output_black = read(4)?;
                let output_white = read(5)?;
                if ![black, white, gamma, output_black, output_white]
                    .iter()
                    .all(|value| value.is_finite())
                    || white <= black
                    || gamma <= 0.0
                {
                    return Err(PointwiseEvaluationError::InvalidParameter { operation: self });
                }
                for channel in &mut result[..3] {
                    let normalized = ((*channel - black) / (white - black)).clamp(0.0, 1.0);
                    *channel =
                        output_black + normalized.powf(1.0 / gamma) * (output_white - output_black);
                }
            }
            Self::ColorMatrix => {
                let mut transformed = [0.0; 4];
                for (row, output) in transformed.iter_mut().enumerate() {
                    for (column, input) in pixel.iter().enumerate() {
                        *output += read(row * 4 + column)? * input;
                    }
                }
                result = transformed;
            }
            Self::Clamp => {
                let minimum = read(0)?;
                let maximum = read(1)?;
                if !minimum.is_finite() || !maximum.is_finite() || minimum > maximum {
                    return Err(PointwiseEvaluationError::InvalidParameter { operation: self });
                }
                for channel in &mut result[..3] {
                    *channel = channel.clamp(minimum, maximum);
                }
            }
            Self::TransferFunction => {
                let exponent = read(0)?;
                if !exponent.is_finite() || exponent == 0.0 {
                    return Err(PointwiseEvaluationError::InvalidParameter { operation: self });
                }
                for channel in &mut result[..3] {
                    *channel = channel.max(0.0).powf(1.0 / exponent);
                }
            }
        }
        Ok(result)
    }

    fn parameter_size(self) -> usize {
        match self {
            Self::Levels => 32,
            Self::ColorMatrix => 64,
            Self::Exposure | Self::Gamma | Self::Clamp | Self::TransferFunction => 16,
        }
    }

    fn wgsl_expression(self, parameter_offset: usize) -> String {
        let parameter = |index: usize| {
            wgsl_parameter_reference(parameter_offset + index * std::mem::size_of::<f32>())
        };
        match self {
            Self::Exposure => format!(
                "value = vec4<f32>(max(value.rgb * pow(vec3<f32>(2.0), vec3<f32>({})), vec3<f32>(0.0)), value.a);",
                parameter(0)
            ),
            Self::Gamma | Self::TransferFunction => format!(
                "value = vec4<f32>(pow(max(value.rgb, vec3<f32>(0.0)), vec3<f32>(1.0 / {})), value.a);",
                parameter(0)
            ),
            Self::Levels => format!(
                "value = vec4<f32>(vec3<f32>({output_black}) + pow(clamp((value.rgb - vec3<f32>({black})) / vec3<f32>({white} - {black}), vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / {gamma})) * vec3<f32>({output_white} - {output_black}), value.a);",
                black = parameter(0),
                white = parameter(1),
                gamma = parameter(2),
                output_black = parameter(4),
                output_white = parameter(5),
            ),
            Self::Clamp => format!(
                "value = vec4<f32>(clamp(value.rgb, vec3<f32>({minimum}), vec3<f32>({maximum})), value.a);",
                minimum = parameter(0),
                maximum = parameter(1),
            ),
            Self::ColorMatrix => {
                let values = (0..3)
                    .map(|row| {
                        let terms = (0..4)
                            .map(|column| {
                                format!("{} * value[{}]", parameter(row * 4 + column), column)
                            })
                            .collect::<Vec<_>>()
                            .join(" + ");
                        format!("({terms})")
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("value = vec4<f32>({values}, value.a);")
            }
        }
    }
}

/// Evaluates a semantic chain in floating point, in dispatch order.
///
/// This reference does not simulate intermediate storage conversions such as RGBA8 rounding.
pub fn evaluate_fused_pointwise(
    operations: &[PointwiseOperation],
    parameter_blocks: &[&[u8]],
    pixel: [f32; 4],
) -> Result<[f32; 4], PointwiseEvaluationError> {
    if operations.len() != parameter_blocks.len() {
        return Err(PointwiseEvaluationError::ParameterLength {
            expected: operations.len(),
            actual: parameter_blocks.len(),
        });
    }
    operations
        .iter()
        .zip(parameter_blocks)
        .try_fold(pixel, |value, (operation, parameters)| {
            operation.evaluate(value, parameters)
        })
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

/// A GPU-generated compute dispatch stored as three little-endian `u32` workgroup counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IndirectDispatch {
    /// Logical buffer containing the 12-byte dispatch argument record.
    pub buffer: BufferId,
    /// Byte offset of the first workgroup count.
    pub offset: u64,
}

fn has_single_readwrite_binding(bindings: &[BufferBinding], buffer: BufferId) -> bool {
    let mut matching = bindings.iter().filter(|binding| binding.buffer == buffer);
    matching
        .next()
        .is_some_and(|binding| binding.access == Access::ReadWrite)
        && matching.next().is_none()
}

/// A storage-buffer compute pass dispatched from GPU-generated workgroup counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndirectBufferComputePass {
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
    /// GPU-generated dispatch source and byte range.
    pub dispatch: IndirectDispatch,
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
    /// Copies one texture resource into a distinct, compatible destination allocation.
    CopyTexture {
        /// Source texture that must declare `COPY_SRC` usage.
        source: TextureId,
        /// Destination texture that must declare `COPY_DST` usage.
        destination: TextureId,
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
    /// A storage-buffer compute dispatch driven by GPU-generated workgroup counts.
    IndirectBufferCompute(IndirectBufferComputePass),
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
            id: TensorId {
                graph_id: 0,
                index: u32::MAX,
            },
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
        /// Provider required by the policy.
        provider: ProviderKind,
        /// Synchronization mechanism required by the policy.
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

/// Direction of a graph-declared image/tensor conversion boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TensorConversionKind {
    /// Copies image data through host-visible staging into a tensor resource.
    ImageToTensor,
    /// Copies tensor data through host-visible staging into an image resource.
    TensorToImage,
}

/// Physical placement currently declared for an image/tensor conversion.
///
/// The neutral graph does not claim device interop or zero-copy. Copy counts describe the
/// logical staging boundary that a future executor must honor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TensorConversionPlacement {
    /// Host-visible staging is required for the conversion.
    HostStaging {
        /// Logical image-to-host readback operations.
        readback_copies: u8,
        /// Logical host-to-image upload operations.
        upload_copies: u8,
    },
}

/// A neutral graph declaration for an image/tensor conversion.
///
/// This record is kept separate from ordinary compute passes until a backend executor owns the
/// staging and synchronization protocol. It is still part of the immutable render plan, so
/// providers and sessions can inspect the resource boundary without inferring it from labels.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorConversionPass {
    /// Human-readable conversion label.
    pub label: String,
    /// Conversion direction.
    pub kind: TensorConversionKind,
    /// Image resource participating in the conversion.
    pub texture: TextureId,
    /// Tensor resource participating in the conversion.
    pub tensor: TensorId,
    /// Explicit staging and logical-copy placement.
    pub placement: TensorConversionPlacement,
}

/// A validated, backend-neutral tensor conversion operation ready for execution.
///
/// The operation owns both logical resource identifiers and the descriptors that define the
/// conversion ABI. Backends must consume this contract rather than inferring shape, layout, or
/// copy direction from labels or resource IDs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorConversionExecution {
    /// Human-readable conversion label.
    pub label: String,
    /// Conversion direction.
    pub kind: TensorConversionKind,
    /// Image resource participating in the conversion.
    pub texture: TextureId,
    /// Validated image descriptor.
    pub texture_desc: TextureDesc,
    /// Tensor resource participating in the conversion.
    pub tensor: TensorId,
    /// Validated tensor descriptor.
    pub tensor_desc: TensorDescriptor,
    /// Explicit host-staging copy policy.
    pub placement: TensorConversionPlacement,
}

/// Typed validation failures for an executable tensor conversion contract.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TensorConversionExecutionError {
    /// The conversion references a resource that is not declared by the plan.
    UnknownTexture {
        /// Identifier of the affected texture.
        texture: TextureId,
    },
    /// The conversion references a tensor that is not declared by the plan.
    UnknownTensor {
        /// Identifier of the affected tensor.
        tensor: TensorId,
    },
    /// Only two-dimensional packed images are supported by this conversion slice.
    UnsupportedTextureDimension {
        /// Identifier of the affected texture.
        texture: TextureId,
        /// Declared resource dimensionality.
        actual: ResourceDimension,
    },
    /// The image format is outside the packed RGBA conversion contract.
    UnsupportedTextureFormat {
        /// Identifier of the affected texture.
        texture: TextureId,
        /// Pixel format declared by the texture.
        format: PixelFormat,
    },
    /// The tensor descriptor is outside the static contiguous F32 contract.
    InvalidTensorDescriptor(TensorDescriptorError),
    /// The tensor layout does not expose a four-channel image extent.
    UnsupportedTensorLayout {
        /// Declared tensor layout.
        layout: TensorLayout,
    },
    /// The tensor shape does not describe four image channels.
    UnsupportedChannelCount {
        /// Number of channels described by the tensor shape.
        channels: usize,
    },
    /// The image extent and tensor extent disagree.
    ExtentMismatch {
        /// Extent of the image resource.
        image: Extent,
        /// Extent represented by the tensor shape.
        tensor: Extent,
    },
    /// The texture usage does not support the declared conversion direction.
    MissingTextureUsage {
        /// Identifier of the affected texture.
        texture: TextureId,
        /// Resource usage required by the operation.
        required: TextureUsage,
    },
    /// The copy counts do not match the declared direction.
    InvalidPlacement {
        /// Conversion direction.
        kind: TensorConversionKind,
        /// Placement declared for the tensor conversion.
        placement: TensorConversionPlacement,
    },
}

impl fmt::Display for TensorConversionExecutionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownTexture { texture } => {
                write!(formatter, "unknown conversion texture {texture:?}")
            }
            Self::UnknownTensor { tensor } => {
                write!(formatter, "unknown conversion tensor {tensor:?}")
            }
            Self::UnsupportedTextureDimension { texture, actual } => write!(
                formatter,
                "conversion texture {texture:?} has unsupported dimension {actual:?}"
            ),
            Self::UnsupportedTextureFormat { texture, format } => write!(
                formatter,
                "conversion texture {texture:?} has unsupported format {format:?}"
            ),
            Self::InvalidTensorDescriptor(error) => {
                write!(formatter, "invalid conversion tensor descriptor: {error}")
            }
            Self::UnsupportedTensorLayout { layout } => {
                write!(
                    formatter,
                    "tensor layout {layout:?} cannot represent an RGBA image"
                )
            }
            Self::UnsupportedChannelCount { channels } => {
                write!(
                    formatter,
                    "conversion tensor must have four channels, got {channels}"
                )
            }
            Self::ExtentMismatch { image, tensor } => {
                write!(
                    formatter,
                    "image extent {image:?} does not match tensor extent {tensor:?}"
                )
            }
            Self::MissingTextureUsage { texture, required } => write!(
                formatter,
                "conversion texture {texture:?} is missing required usage {required:?}"
            ),
            Self::InvalidPlacement { kind, placement } => write!(
                formatter,
                "conversion direction {kind:?} is incompatible with placement {placement:?}"
            ),
        }
    }
}

impl Error for TensorConversionExecutionError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::InvalidTensorDescriptor(error) => Some(error),
            _ => None,
        }
    }
}

/// An immutable validated execution plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderPlan {
    graph_id: u64,
    textures: Vec<TextureResource>,
    buffers: Vec<BufferResource>,
    tensors: Vec<TensorResource>,
    passes: Vec<Pass>,
    pass_ids: Vec<PassId>,
    parameter_slots: Vec<GraphParameterSlot>,
    steps: Vec<PlanStep>,
    tensor_conversions: Vec<TensorConversionPass>,
    shader_sources: Vec<(ShaderId, String)>,
    pointwise_semantics: Vec<(ShaderId, PointwiseSemantics)>,
    fused_operations: Vec<(ShaderId, Vec<PointwiseOperation>)>,
    selected_textures: Vec<TextureId>,
    history_textures: Vec<TextureId>,
    runtime_repeat_regions: Vec<RuntimeRepeatRegion>,
}

/// Conservative logical lifetime of one graph resource in an immutable render plan.
///
/// Pass indices refer to the plan's execution order. An absent endpoint means that the resource
/// is declared but never referenced by an executable pass. This is a logical schedule only; it
/// does not extend the lifetime of backend allocations or synchronization leases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceLifetime {
    /// First pass that reads or writes the texture.
    pub first_use: Option<usize>,
    /// Last pass that reads or writes the texture.
    pub last_use: Option<usize>,
}

impl ResourceLifetime {
    /// Returns whether two non-empty lifetimes overlap in execution order.
    pub fn overlaps(self, other: Self) -> bool {
        match (
            self.first_use,
            self.last_use,
            other.first_use,
            other.last_use,
        ) {
            (Some(left_first), Some(left_last), Some(right_first), Some(right_last)) => {
                left_first <= right_last && right_first <= left_last
            }
            _ => false,
        }
    }
}

/// Backward-compatible name for texture-only lifetime queries.
pub type TextureLifetime = ResourceLifetime;

/// Selects a typed texture or storage-buffer resource for allocation planning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AllocationResource {
    /// A logical texture allocation.
    Texture(TextureId),
    /// A logical storage-buffer allocation.
    Buffer(BufferId),
}

impl AllocationResource {
    /// Returns the selected texture, if this is a texture resource.
    pub const fn texture(self) -> Option<TextureId> {
        match self {
            Self::Texture(texture) => Some(texture),
            Self::Buffer(_) => None,
        }
    }

    /// Returns the selected buffer, if this is a buffer resource.
    pub const fn buffer(self) -> Option<BufferId> {
        match self {
            Self::Texture(_) => None,
            Self::Buffer(buffer) => Some(buffer),
        }
    }

    /// Returns whether this resource is a texture.
    pub const fn is_texture(self) -> bool {
        matches!(self, Self::Texture(_))
    }

    /// Returns whether this resource is a storage buffer.
    pub const fn is_buffer(self) -> bool {
        matches!(self, Self::Buffer(_))
    }
}

/// The level at which two transient resources may be reused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AllocationReuseLevel {
    /// The neutral planner assigned both logical resources to one transient slot.
    LogicalSlot,
    /// A backend reused one resource handle across compatible non-overlapping transient uses or
    /// after a completed pooled allocation.
    ResourceHandle,
    /// A backend proved that two resources share driver-managed memory.
    PhysicalMemory,
}

/// A typed, backend-neutral decision to reuse one transient allocation slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocationAliasDecision {
    /// First logical resource in declaration/lifetime order.
    pub first: AllocationResource,
    /// Second logical resource that can reuse the slot after `first` completes.
    pub second: AllocationResource,
    /// Shared logical slot selected by the deterministic planner.
    pub slot: AllocationSlotId,
    /// Reuse level proven by this decision.
    pub level: AllocationReuseLevel,
}

/// Why a requested logical alias decision is invalid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocationAliasError {
    /// A resource does not belong to the allocation plan.
    UnknownResource {
        /// Logical allocation resource involved in the decision.
        resource: AllocationResource,
    },
    /// A resource cannot alias itself.
    SameResource {
        /// Logical allocation resource involved in the decision.
        resource: AllocationResource,
    },
    /// External resources are owned by the caller and cannot be transiently reused.
    ExternalResource {
        /// Logical allocation resource involved in the decision.
        resource: AllocationResource,
    },
    /// Persistent history resources cannot alias transient resources.
    HistoryResource {
        /// Logical allocation resource involved in the decision.
        resource: AllocationResource,
    },
    /// A declared resource is never used by an executable step.
    UnusedResource {
        /// Logical allocation resource involved in the decision.
        resource: AllocationResource,
    },
    /// Resource lifetimes overlap in the canonical execution order.
    OverlappingLifetimes {
        /// First logical allocation resource in the comparison.
        first: AllocationResource,
        /// Second logical allocation resource in the comparison.
        second: AllocationResource,
    },
    /// Descriptors or resource kinds are not physically compatible.
    IncompatibleDescriptors {
        /// First logical allocation resource in the comparison.
        first: AllocationResource,
        /// Second logical allocation resource in the comparison.
        second: AllocationResource,
    },
    /// The planner did not assign both resources to the same logical slot.
    DifferentSlots {
        /// First logical allocation resource in the comparison.
        first: AllocationResource,
        /// Second logical allocation resource in the comparison.
        second: AllocationResource,
    },
}

impl fmt::Display for AllocationAliasError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownResource { resource } => {
                write!(formatter, "unknown allocation resource {resource:?}")
            }
            Self::SameResource { resource } => {
                write!(formatter, "resource {resource:?} cannot alias itself")
            }
            Self::ExternalResource { resource } => write!(
                formatter,
                "external resource {resource:?} cannot be aliased"
            ),
            Self::HistoryResource { resource } => {
                write!(formatter, "history resource {resource:?} cannot be aliased")
            }
            Self::UnusedResource { resource } => {
                write!(formatter, "unused resource {resource:?} cannot be aliased")
            }
            Self::OverlappingLifetimes { first, second } => {
                write!(
                    formatter,
                    "allocation lifetimes overlap for {first:?} and {second:?}"
                )
            }
            Self::IncompatibleDescriptors { first, second } => {
                write!(
                    formatter,
                    "allocation descriptors are incompatible for {first:?} and {second:?}"
                )
            }
            Self::DifferentSlots { first, second } => {
                write!(
                    formatter,
                    "resources {first:?} and {second:?} were not assigned to one slot"
                )
            }
        }
    }
}

impl Error for AllocationAliasError {}

/// Typed physical-compatibility key used by the neutral allocation planner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AllocationClass {
    /// Exact texture descriptor compatibility.
    Texture(TextureDesc),
    /// Exact storage-buffer descriptor compatibility.
    Buffer(BufferDesc),
}

/// Stable identifier for a planned transient allocation slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AllocationSlotId(u32);

impl AllocationSlotId {
    /// Returns the deterministic zero-based slot index.
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// One physical-compatibility class in a neutral allocation plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AllocationSlot {
    /// Stable slot identity assigned by the planner.
    pub id: AllocationSlotId,
    /// Exact descriptor class shared by resources assigned to this slot.
    pub class: AllocationClass,
}

/// Lifetime and assignment facts for one logical texture or buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceAllocation {
    /// Typed graph resource described by this record.
    pub resource: AllocationResource,
    /// Conservative plan-order lifetime.
    pub lifetime: ResourceLifetime,
    /// Whether the resource is supplied by the caller.
    pub external: bool,
    /// Whether the resource is persistent temporal history.
    pub history: bool,
    /// Planned transient slot, or `None` for excluded or unused resources.
    pub slot: Option<AllocationSlotId>,
}

/// Deterministic backend-neutral allocation plan for graph textures and buffers.
///
/// The planner uses exact descriptor equality and non-overlapping executable lifetimes. External
/// resources and persistent history textures are intentionally excluded from slot assignment.
/// The result is a scheduling contract for a backend; it is not proof that physical memory was
/// aliased. Backends must still account for usage compatibility, synchronization, and ownership.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllocationPlan {
    resources: Vec<ResourceAllocation>,
    slots: Vec<AllocationSlot>,
    peak_live_resources: usize,
}

/// Logical payload totals derived from immutable graph descriptors.
///
/// Texture slots are counted once, imported/history/unused textures are counted individually, and
/// every buffer descriptor is counted separately. This estimate does not describe native texture
/// layout, allocator overhead, physical aliasing, or driver memory use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KnownPayloadEstimate {
    /// Packed payload of transient texture allocation-plan slots.
    pub transient_texture_slot_bytes: u64,
    /// Packed payload of textures without a transient allocation-plan slot.
    pub non_slotted_texture_bytes: u64,
    /// Packed payload of persistent history textures, counted once per session.
    pub history_texture_bytes: u64,
    /// Sum of every declared graph buffer descriptor, without assuming buffer aliasing.
    pub buffer_bytes: u64,
    /// Payload of separately allocated uniform buffers used by plan compute passes.
    pub uniform_buffer_bytes: u64,
    /// Checked sum of all five reported categories.
    pub total_bytes: u64,
}

/// Failure while summing descriptor payloads into a [`KnownPayloadEstimate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KnownPayloadEstimateError {
    /// One texture descriptor's packed texel payload exceeds the `u64` domain.
    TextureSizeOverflow,
    /// A pinned output texture does not belong to this render plan.
    UnknownPinnedTexture {
        /// Identifier of the affected texture.
        texture: TextureId,
    },
    /// A runtime-repeat pass does not belong to this render plan.
    UnknownRuntimeRepeatPass {
        /// Identifier of the affected pass.
        pass: PassId,
    },
    /// Aligned uniform parameter payload exceeds the `u64` domain.
    UniformSizeOverflow,
    /// The sum of otherwise representable descriptor payloads exceeds the `u64` domain.
    TotalOverflow,
}

impl fmt::Display for KnownPayloadEstimateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TextureSizeOverflow => formatter.write_str("texture payload exceeds u64"),
            Self::UnknownPinnedTexture { texture } => {
                write!(
                    formatter,
                    "pinned texture {texture:?} is not in this render plan"
                )
            }
            Self::UnknownRuntimeRepeatPass { pass } => {
                write!(
                    formatter,
                    "runtime-repeat pass {pass:?} is not in this render plan"
                )
            }
            Self::UniformSizeOverflow => formatter.write_str("uniform payload exceeds u64"),
            Self::TotalOverflow => formatter.write_str("known payload total exceeds u64"),
        }
    }
}

impl Error for KnownPayloadEstimateError {}

fn texture_payload_bytes(desc: TextureDesc) -> Result<u64, KnownPayloadEstimateError> {
    let mut width = u64::from(desc.extent.width);
    let mut height = u64::from(desc.extent.height);
    let mut depth = u64::from(desc.extent.depth);
    let mut texels = 0_u64;
    for _ in 0..desc.mip_levels {
        let mip_texels = width
            .checked_mul(height)
            .and_then(|size| size.checked_mul(depth))
            .ok_or(KnownPayloadEstimateError::TextureSizeOverflow)?;
        texels = texels
            .checked_add(mip_texels)
            .ok_or(KnownPayloadEstimateError::TextureSizeOverflow)?;
        width = (width / 2).max(1);
        height = (height / 2).max(1);
        depth = (depth / 2).max(1);
    }
    let bytes_per_texel = u64::try_from(desc.format.bytes_per_texel())
        .map_err(|_| KnownPayloadEstimateError::TextureSizeOverflow)?;
    texels
        .checked_mul(u64::from(desc.array_layers))
        .and_then(|size| size.checked_mul(bytes_per_texel))
        .ok_or(KnownPayloadEstimateError::TextureSizeOverflow)
}

fn aligned_uniform_payload_bytes(size: usize) -> Result<u64, KnownPayloadEstimateError> {
    let aligned = size
        .max(16)
        .checked_add(15)
        .map(|size| size / 16 * 16)
        .ok_or(KnownPayloadEstimateError::UniformSizeOverflow)?;
    u64::try_from(aligned).map_err(|_| KnownPayloadEstimateError::UniformSizeOverflow)
}

fn pass_uniform_payload_bytes(pass: &Pass) -> Result<u64, KnownPayloadEstimateError> {
    match pass {
        Pass::Compute(compute) => aligned_uniform_payload_bytes(compute.parameters.len()),
        Pass::MixedCompute(compute) if !compute.parameters.is_empty() => {
            aligned_uniform_payload_bytes(compute.parameters.len())
        }
        _ => Ok(0),
    }
}

impl AllocationPlan {
    /// Returns resource records in stable texture-then-buffer declaration order.
    pub fn resources(&self) -> &[ResourceAllocation] {
        &self.resources
    }

    /// Returns planned transient slots in ascending deterministic slot order.
    pub fn slots(&self) -> &[AllocationSlot] {
        &self.slots
    }

    /// Returns the planned record for one logical resource.
    pub fn resource(&self, resource: impl Into<AllocationResource>) -> Option<&ResourceAllocation> {
        let resource = resource.into();
        self.resources
            .iter()
            .find(|record| record.resource == resource)
    }

    /// Returns the number of distinct transient allocation slots.
    pub const fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Returns the maximum number of simultaneously live allocatable resources.
    pub const fn peak_live_resources(&self) -> usize {
        self.peak_live_resources
    }

    /// Returns how many logical resources reuse an already assigned transient slot.
    pub fn logical_reuse_count(&self) -> usize {
        self.resources
            .iter()
            .filter(|resource| resource.slot.is_some())
            .count()
            .saturating_sub(self.slots.len())
    }

    /// Validates and returns the deterministic logical-slot reuse decision for two resources.
    pub fn logical_alias_decision(
        &self,
        first: AllocationResource,
        second: AllocationResource,
    ) -> Result<AllocationAliasDecision, AllocationAliasError> {
        if first == second {
            return Err(AllocationAliasError::SameResource { resource: first });
        }
        let first_record = self
            .resource(first)
            .ok_or(AllocationAliasError::UnknownResource { resource: first })?;
        let second_record = self
            .resource(second)
            .ok_or(AllocationAliasError::UnknownResource { resource: second })?;
        for record in [first_record, second_record] {
            if record.external {
                return Err(AllocationAliasError::ExternalResource {
                    resource: record.resource,
                });
            }
            if record.history {
                return Err(AllocationAliasError::HistoryResource {
                    resource: record.resource,
                });
            }
            if record.lifetime.first_use.is_none() || record.lifetime.last_use.is_none() {
                return Err(AllocationAliasError::UnusedResource {
                    resource: record.resource,
                });
            }
        }
        let first_slot = self.allocation_slot(first);
        let second_slot = self.allocation_slot(second);
        if first_slot.map(|slot| slot.class) != second_slot.map(|slot| slot.class) {
            return Err(AllocationAliasError::IncompatibleDescriptors { first, second });
        }
        if first_record.lifetime.overlaps(second_record.lifetime) {
            return Err(AllocationAliasError::OverlappingLifetimes { first, second });
        }
        match (first_record.slot, second_record.slot) {
            (Some(first_slot), Some(second_slot)) if first_slot == second_slot => {
                Ok(AllocationAliasDecision {
                    first,
                    second,
                    slot: first_slot,
                    level: AllocationReuseLevel::LogicalSlot,
                })
            }
            _ => Err(AllocationAliasError::DifferentSlots { first, second }),
        }
    }

    fn allocation_slot(&self, resource: AllocationResource) -> Option<&AllocationSlot> {
        self.resource(resource)
            .and_then(|record| record.slot)
            .and_then(|slot| self.slots.iter().find(|candidate| candidate.id == slot))
    }
}

impl From<TextureId> for AllocationResource {
    fn from(texture: TextureId) -> Self {
        Self::Texture(texture)
    }
}

impl From<BufferId> for AllocationResource {
    fn from(buffer: BufferId) -> Self {
        Self::Buffer(buffer)
    }
}

/// Logical allocation facts for one graph texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureAllocationInspection {
    /// Logical texture described by this record.
    pub texture: TextureId,
    /// Conservative plan-order lifetime.
    pub lifetime: TextureLifetime,
    /// Whether the texture is supplied by the caller.
    pub external: bool,
    /// Whether the texture is persistent temporal history.
    pub history: bool,
}

/// Backend-neutral allocation and lifetime inspection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllocationInspection {
    textures: Vec<TextureAllocationInspection>,
    peak_live_textures: usize,
    aliasing_candidates: Vec<(TextureId, TextureId)>,
    aliasing_decisions: Vec<(TextureId, TextureId)>,
}

impl AllocationInspection {
    /// Returns logical texture allocation records in declaration order.
    pub fn textures(&self) -> &[TextureAllocationInspection] {
        &self.textures
    }

    /// Returns one logical texture allocation record.
    pub fn texture(&self, texture: TextureId) -> Option<&TextureAllocationInspection> {
        self.textures
            .iter()
            .find(|record| record.texture == texture)
    }

    /// Returns the maximum number of simultaneously live logical textures.
    pub const fn peak_live_textures(&self) -> usize {
        self.peak_live_textures
    }

    /// Returns conservative pairs of transient textures whose logical lifetimes do not overlap.
    ///
    /// These are candidates for backend-owned physical reuse, not proof that two GPU handles
    /// were aliased. A backend must still validate usage flags, allocation compatibility, and
    /// synchronization before reusing storage.
    pub fn aliasing_candidates(&self) -> &[(TextureId, TextureId)] {
        &self.aliasing_candidates
    }

    /// Returns physical alias decisions, which are absent until a backend proves them.
    pub fn aliasing_decisions(&self) -> &[(TextureId, TextureId)] {
        &self.aliasing_decisions
    }
}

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
    /// Computes conservative lifetimes for all logical textures and storage buffers.
    ///
    /// The returned order is stable: textures in declaration order followed by buffers in
    /// declaration order. Lifetimes are indexed by the canonical [`PlanStep`] sequence, so an
    /// image/tensor conversion keeps its source texture live across the explicit boundary.
    pub fn resource_lifetimes(&self) -> Vec<(AllocationResource, ResourceLifetime)> {
        let mut lifetimes = self
            .textures
            .iter()
            .map(|resource| {
                (
                    AllocationResource::Texture(resource.id),
                    ResourceLifetime {
                        first_use: None,
                        last_use: None,
                    },
                )
            })
            .chain(self.buffers.iter().map(|resource| {
                (
                    AllocationResource::Buffer(resource.id),
                    ResourceLifetime {
                        first_use: None,
                        last_use: None,
                    },
                )
            }))
            .collect::<Vec<_>>();

        for (step_index, step) in self.steps.iter().enumerate() {
            let resources = match step {
                PlanStep::Pass { pass, .. } => pass_textures(pass)
                    .map(AllocationResource::Texture)
                    .chain(
                        pass_buffers(pass)
                            .into_iter()
                            .map(AllocationResource::Buffer),
                    )
                    .collect::<Vec<_>>(),
                PlanStep::TensorConversion { conversion, .. } => {
                    vec![AllocationResource::Texture(conversion.texture)]
                }
            };
            for resource in resources {
                if let Some((_, lifetime)) = lifetimes
                    .iter_mut()
                    .find(|(declared, _)| *declared == resource)
                {
                    lifetime.first_use.get_or_insert(step_index);
                    lifetime.last_use = Some(step_index);
                }
            }
        }

        lifetimes
    }

    /// Computes conservative lifetimes for all logical textures.
    pub fn texture_lifetimes(&self) -> Vec<(TextureId, TextureLifetime)> {
        self.resource_lifetimes()
            .into_iter()
            .filter_map(|(resource, lifetime)| match resource {
                AllocationResource::Texture(texture) => Some((texture, lifetime)),
                AllocationResource::Buffer(_) => None,
            })
            .collect()
    }

    /// Drops texture and buffer declarations unused by executable steps unless retained by the
    /// caller. Resource IDs and the order of remaining declarations stay unchanged. History
    /// textures and runtime-repeat condition buffers keep their descriptors.
    pub fn discard_unused_allocations(&mut self, retained: &[AllocationResource]) {
        let mut used = retained.iter().copied().collect::<HashSet<_>>();
        used.extend(
            self.history_textures
                .iter()
                .copied()
                .map(AllocationResource::Texture),
        );
        used.extend(
            self.runtime_repeat_regions
                .iter()
                .map(|region| AllocationResource::Buffer(region.condition_buffer)),
        );
        for step in &self.steps {
            match step {
                PlanStep::Pass { pass, .. } => {
                    used.extend(pass_textures(pass).map(AllocationResource::Texture));
                    used.extend(
                        pass_buffers(pass)
                            .into_iter()
                            .map(AllocationResource::Buffer),
                    );
                }
                PlanStep::TensorConversion { conversion, .. } => {
                    used.insert(AllocationResource::Texture(conversion.texture));
                }
            }
        }
        self.textures
            .retain(|resource| used.contains(&AllocationResource::Texture(resource.id)));
        self.buffers
            .retain(|resource| used.contains(&AllocationResource::Buffer(resource.id)));
    }

    /// Builds a deterministic transient allocation schedule for textures and storage buffers.
    ///
    /// Resources are considered in first-use order, then by resource kind and graph-local index.
    /// A resource reuses the first compatible slot whose prior lifetime ended before its first
    /// use. External resources, persistent history textures, and resources never referenced by
    /// an executable pass receive no slot and never contribute to the peak transient count.
    pub fn allocation_plan(&self) -> AllocationPlan {
        let lifetimes = self.resource_lifetimes();
        let mut resources = self
            .textures
            .iter()
            .map(|resource| ResourceAllocation {
                resource: AllocationResource::Texture(resource.id),
                lifetime: lifetime_for(&lifetimes, AllocationResource::Texture(resource.id)),
                external: resource.external,
                history: self.is_history_texture(resource.id),
                slot: None,
            })
            .chain(self.buffers.iter().map(|resource| ResourceAllocation {
                resource: AllocationResource::Buffer(resource.id),
                lifetime: lifetime_for(&lifetimes, AllocationResource::Buffer(resource.id)),
                external: resource.external,
                history: false,
                slot: None,
            }))
            .collect::<Vec<_>>();

        let mut candidates = resources
            .iter()
            .filter_map(|record| {
                record.lifetime.first_use?;
                record.lifetime.last_use?;
                if record.external || record.history {
                    return None;
                }
                Some((
                    record.resource,
                    record.lifetime,
                    self.allocation_class(record.resource),
                ))
            })
            .collect::<Vec<_>>();
        candidates.sort_by_key(|(resource, lifetime, _)| {
            (
                lifetime.first_use.unwrap_or(usize::MAX),
                allocation_resource_order(*resource),
                lifetime.last_use.unwrap_or(usize::MAX),
            )
        });

        struct SlotState {
            slot: AllocationSlot,
            last_use: usize,
        }

        let mut slot_states = Vec::<SlotState>::new();
        for (resource, lifetime, class) in candidates {
            let first_use = lifetime
                .first_use
                .expect("allocation candidates have a first use");
            let last_use = lifetime
                .last_use
                .expect("allocation candidates have a last use");
            let slot = slot_states
                .iter_mut()
                .find(|state| state.slot.class == class && state.last_use < first_use)
                .map(|state| {
                    state.last_use = last_use;
                    state.slot.id
                })
                .unwrap_or_else(|| {
                    let id = AllocationSlotId(slot_states.len() as u32);
                    slot_states.push(SlotState {
                        slot: AllocationSlot { id, class },
                        last_use,
                    });
                    id
                });
            if let Some(record) = resources
                .iter_mut()
                .find(|record| record.resource == resource)
            {
                record.slot = Some(slot);
            }
        }

        let peak_live_resources = (0..self.steps.len())
            .map(|pass| {
                resources
                    .iter()
                    .filter(|record| {
                        record.slot.is_some()
                            && record.lifetime.first_use.is_some_and(|first| first <= pass)
                            && record.lifetime.last_use.is_some_and(|last| pass <= last)
                    })
                    .count()
            })
            .max()
            .unwrap_or(0);

        AllocationPlan {
            resources,
            slots: slot_states.into_iter().map(|state| state.slot).collect(),
            peak_live_resources,
        }
    }

    /// Estimates known packed payload from the plan's texture allocation slots and descriptors.
    ///
    /// Transient texture slots are counted once. External and unused textures have no slot and are
    /// counted individually; persistent history textures are reported separately and counted once.
    /// Every buffer is counted from its descriptor because the
    /// current executor retains each graph buffer independently. This is deterministic logical
    /// payload, not a prediction of driver or allocator residency.
    pub fn known_payload_estimate(
        &self,
    ) -> Result<KnownPayloadEstimate, KnownPayloadEstimateError> {
        let allocation = self.allocation_plan();
        let mut estimate = KnownPayloadEstimate::default();

        for slot in allocation.slots() {
            if let AllocationClass::Texture(desc) = slot.class {
                estimate.transient_texture_slot_bytes = estimate
                    .transient_texture_slot_bytes
                    .checked_add(texture_payload_bytes(desc)?)
                    .ok_or(KnownPayloadEstimateError::TotalOverflow)?;
            }
        }

        for texture in &self.textures {
            let resource = allocation
                .resource(AllocationResource::Texture(texture.id))
                .expect("every declared texture has an allocation record");
            if resource.slot.is_none() {
                let total = if resource.history {
                    &mut estimate.history_texture_bytes
                } else {
                    &mut estimate.non_slotted_texture_bytes
                };
                *total = total
                    .checked_add(texture_payload_bytes(texture.desc)?)
                    .ok_or(KnownPayloadEstimateError::TotalOverflow)?;
            }
        }

        for buffer in &self.buffers {
            estimate.buffer_bytes = estimate
                .buffer_bytes
                .checked_add(buffer.desc.size)
                .ok_or(KnownPayloadEstimateError::TotalOverflow)?;
        }

        estimate.total_bytes = estimate
            .transient_texture_slot_bytes
            .checked_add(estimate.non_slotted_texture_bytes)
            .and_then(|total| total.checked_add(estimate.history_texture_bytes))
            .and_then(|total| total.checked_add(estimate.buffer_bytes))
            .ok_or(KnownPayloadEstimateError::TotalOverflow)?;
        Ok(estimate)
    }

    /// Estimates known payload for one execution of this plan with selected texture outputs.
    ///
    /// Selected textures assigned to a transient slot need separate allocations when readback
    /// pinning prevents the remaining slot members from sharing their allocation. The estimate
    /// adds exactly the additional handles needed for the selected set. It also includes the
    /// aligned uniform buffers retained for every plan pass and the maximum additional replay of
    /// runtime-repeat bodies. It is a conservative logical payload estimate; it excludes upload
    /// and readback staging, temporal-history allocations, host payloads, allocator overhead, and
    /// driver-private residency.
    pub fn known_execution_payload_estimate(
        &self,
        pinned_textures: &[TextureId],
    ) -> Result<KnownPayloadEstimate, KnownPayloadEstimateError> {
        let allocation = self.allocation_plan();
        let mut estimate = self.known_payload_estimate()?;
        let mut unique_pinned = Vec::with_capacity(pinned_textures.len());

        for texture in pinned_textures.iter().copied() {
            if unique_pinned.contains(&texture) {
                continue;
            }
            self.textures
                .iter()
                .find(|resource| resource.id == texture)
                .ok_or(KnownPayloadEstimateError::UnknownPinnedTexture { texture })?;
            unique_pinned.push(texture);
        }

        for slot in allocation.slots() {
            let AllocationClass::Texture(desc) = slot.class else {
                continue;
            };
            let members = allocation
                .resources()
                .iter()
                .filter(|resource| resource.slot == Some(slot.id))
                .collect::<Vec<_>>();
            let pinned_members = members
                .iter()
                .filter(|resource| {
                    matches!(resource.resource, AllocationResource::Texture(texture) if unique_pinned.contains(&texture))
                })
                .count();
            let additional_handles = if pinned_members == members.len() {
                pinned_members.saturating_sub(1)
            } else {
                pinned_members
            };
            if additional_handles != 0 {
                let bytes = texture_payload_bytes(desc)?
                    .checked_mul(
                        u64::try_from(additional_handles)
                            .map_err(|_| KnownPayloadEstimateError::TotalOverflow)?,
                    )
                    .ok_or(KnownPayloadEstimateError::TotalOverflow)?;
                estimate.transient_texture_slot_bytes = estimate
                    .transient_texture_slot_bytes
                    .checked_add(bytes)
                    .ok_or(KnownPayloadEstimateError::TotalOverflow)?;
            }
        }

        let pass_uniform_bytes = self
            .passes
            .iter()
            .map(pass_uniform_payload_bytes)
            .collect::<Result<Vec<_>, _>>()?;
        let mut uniform_bytes = pass_uniform_bytes.iter().try_fold(0_u64, |total, bytes| {
            total
                .checked_add(*bytes)
                .ok_or(KnownPayloadEstimateError::TotalOverflow)
        })?;

        for region in &self.runtime_repeat_regions {
            let repeated_bytes = region.passes.iter().try_fold(0_u64, |total, pass_id| {
                let index = self.pass_ids.iter().position(|id| id == pass_id).ok_or(
                    KnownPayloadEstimateError::UnknownRuntimeRepeatPass { pass: *pass_id },
                )?;
                let bytes = pass_uniform_bytes.get(index).ok_or(
                    KnownPayloadEstimateError::UnknownRuntimeRepeatPass { pass: *pass_id },
                )?;
                total
                    .checked_add(*bytes)
                    .ok_or(KnownPayloadEstimateError::TotalOverflow)
            })?;
            let repeated_bytes = repeated_bytes
                .checked_mul(region.maximum_repeats)
                .ok_or(KnownPayloadEstimateError::TotalOverflow)?;
            uniform_bytes = uniform_bytes
                .checked_add(repeated_bytes)
                .ok_or(KnownPayloadEstimateError::TotalOverflow)?;
        }

        estimate.uniform_buffer_bytes = uniform_bytes;
        estimate.total_bytes = estimate
            .transient_texture_slot_bytes
            .checked_add(estimate.non_slotted_texture_bytes)
            .and_then(|total| total.checked_add(estimate.history_texture_bytes))
            .and_then(|total| total.checked_add(estimate.buffer_bytes))
            .and_then(|total| total.checked_add(estimate.uniform_buffer_bytes))
            .ok_or(KnownPayloadEstimateError::TotalOverflow)?;
        Ok(estimate)
    }

    fn allocation_class(&self, resource: AllocationResource) -> AllocationClass {
        match resource {
            AllocationResource::Texture(texture) => AllocationClass::Texture(
                self.textures
                    .iter()
                    .find(|declared| declared.id == texture)
                    .expect("allocation resource belongs to this plan")
                    .desc,
            ),
            AllocationResource::Buffer(buffer) => AllocationClass::Buffer(
                self.buffers
                    .iter()
                    .find(|declared| declared.id == buffer)
                    .expect("allocation resource belongs to this plan")
                    .desc,
            ),
        }
    }

    /// Reports logical texture allocation facts derived from the immutable plan.
    ///
    /// The report includes conservative non-overlapping transient pairs that a backend may
    /// consider for physical reuse. It does not claim that the backend actually aliased them.
    pub fn allocation_inspection(&self) -> AllocationInspection {
        let lifetimes = self.texture_lifetimes();
        let textures = self
            .textures
            .iter()
            .map(|resource| TextureAllocationInspection {
                texture: resource.id,
                lifetime: lifetimes
                    .iter()
                    .find(|(texture, _)| *texture == resource.id)
                    .map(|(_, lifetime)| *lifetime)
                    .expect("every texture has a lifetime report"),
                external: resource.external,
                history: self.is_history_texture(resource.id),
            })
            .collect::<Vec<_>>();
        let peak_live_textures = (0..self.steps.len())
            .map(|pass| {
                textures
                    .iter()
                    .filter(|texture| {
                        texture
                            .lifetime
                            .first_use
                            .is_some_and(|first| first <= pass)
                            && texture.lifetime.last_use.is_some_and(|last| pass <= last)
                    })
                    .count()
            })
            .max()
            .unwrap_or(0);
        let aliasing_candidates = textures
            .iter()
            .enumerate()
            .flat_map(|(left_index, left)| {
                textures
                    .iter()
                    .skip(left_index + 1)
                    .filter_map(move |right| {
                        if left.external
                            || right.external
                            || left.history
                            || right.history
                            || left.lifetime.first_use.is_none()
                            || right.lifetime.first_use.is_none()
                        {
                            return None;
                        }
                        let left_resource = self
                            .textures
                            .iter()
                            .find(|resource| resource.id == left.texture)?;
                        let right_resource = self
                            .textures
                            .iter()
                            .find(|resource| resource.id == right.texture)?;
                        if left_resource.desc != right_resource.desc
                            || lifetimes_overlap(left.lifetime, right.lifetime)
                        {
                            return None;
                        }
                        Some((left.texture, right.texture))
                    })
            })
            .collect();
        AllocationInspection {
            textures,
            peak_live_textures,
            aliasing_candidates,
            aliasing_decisions: Vec::new(),
        }
    }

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
            .get(tensor.index() as usize)
            .filter(|resource| resource.id == tensor)
    }

    /// Returns image/tensor conversion declarations in graph attachment order.
    pub fn tensor_conversions(&self) -> &[TensorConversionPass] {
        &self.tensor_conversions
    }

    /// Returns the canonical ordered execution steps, including tensor conversions.
    pub fn steps(&self) -> &[PlanStep] {
        &self.steps
    }

    /// Returns runtime repeat regions whose initial chunk is present in this plan.
    pub fn runtime_repeat_regions(&self) -> &[RuntimeRepeatRegion] {
        &self.runtime_repeat_regions
    }

    /// Resolves and validates one conversion step into the backend-neutral execution ABI.
    ///
    /// This method is intentionally owned by the immutable plan. Executors therefore receive
    /// descriptors that were validated against the plan's resource table instead of reconstructing
    /// shape or direction from a conversion label.
    pub fn tensor_conversion_execution(
        &self,
        conversion: &TensorConversionPass,
    ) -> Result<TensorConversionExecution, TensorConversionExecutionError> {
        let texture_resource = self
            .textures
            .get(conversion.texture.index() as usize)
            .filter(|resource| resource.id == conversion.texture)
            .ok_or(TensorConversionExecutionError::UnknownTexture {
                texture: conversion.texture,
            })?;
        let tensor_resource = self
            .tensors
            .get(conversion.tensor.index() as usize)
            .filter(|resource| resource.id == conversion.tensor)
            .ok_or(TensorConversionExecutionError::UnknownTensor {
                tensor: conversion.tensor,
            })?;
        validate_tensor_conversion_contract(
            conversion,
            texture_resource.desc,
            &tensor_resource.descriptor,
        )?;
        Ok(TensorConversionExecution {
            label: conversion.label.clone(),
            kind: conversion.kind,
            texture: conversion.texture,
            texture_desc: texture_resource.desc,
            tensor: conversion.tensor,
            tensor_desc: tensor_resource.descriptor.clone(),
            placement: conversion.placement,
        })
    }

    /// Returns all passes in execution order.
    pub fn passes(&self) -> &[Pass] {
        &self.passes
    }

    /// Returns graph-local pass identities in the same order as [`Self::passes`].
    pub fn pass_ids(&self) -> &[PassId] {
        &self.pass_ids
    }

    /// Returns typed frame-varying slots retained by this optimized plan.
    pub fn parameter_slots(&self) -> &[GraphParameterSlot] {
        &self.parameter_slots
    }

    /// Validates every update against this plan without changing plan or session state.
    pub fn validate_parameter_snapshot(
        &self,
        snapshot: &GraphParameterSnapshot,
    ) -> Result<(), GraphParameterError> {
        for update in &snapshot.updates {
            if update.id.graph_id != self.graph_id {
                return Err(GraphParameterError::ForeignGraph { id: update.id });
            }
            let Some(slot) = self
                .parameter_slots
                .iter()
                .find(|slot| slot.id == update.id)
            else {
                return Err(GraphParameterError::UnknownParameter { id: update.id });
            };
            slot.accepts(update.value)?;
        }
        Ok(())
    }

    /// Materializes one pass's parameter bytes with this snapshot's validated overrides.
    ///
    /// The immutable plan remains untouched. `None` means this pass has no update in the
    /// snapshot, allowing a backend to use its existing parameter slice without allocation.
    pub fn resolve_parameter_bytes_for_pass(
        &self,
        pass: PassId,
        snapshot: &GraphParameterSnapshot,
    ) -> Result<Option<Vec<u8>>, GraphParameterError> {
        if pass.graph_id != self.graph_id {
            return Err(GraphParameterError::ForeignGraphParameterPass { pass });
        }
        let Some(pass_index) = self
            .pass_ids
            .iter()
            .position(|candidate| *candidate == pass)
        else {
            return Err(GraphParameterError::InvalidPass { pass });
        };
        let Pass::Compute(compute) = &self.passes[pass_index] else {
            return Err(GraphParameterError::InvalidPass { pass });
        };
        let mut resolved = None;
        for slot in self.parameter_slots.iter().filter(|slot| slot.pass == pass) {
            let Some(update) = snapshot.updates.iter().find(|update| update.id == slot.id) else {
                continue;
            };
            let value = slot.accepts(update.value)?;
            let bytes = resolved.get_or_insert_with(|| compute.parameters.clone());
            let end = slot.byte_offset + std::mem::size_of::<f32>();
            bytes[slot.byte_offset..end].copy_from_slice(&value.to_ne_bytes());
        }
        Ok(resolved)
    }

    /// Returns the semantic operation sequence attached to a generated fused pass.
    pub fn fused_operations(&self, pass: &PassId) -> Option<&[PointwiseOperation]> {
        self.fused_operations
            .iter()
            .find(|(shader, _)| {
                self.passes
                    .iter()
                    .zip(&self.pass_ids)
                    .any(|(candidate, id)| id == pass && pass_shader(candidate) == Some(shader))
            })
            .map(|(_, operations)| operations.as_slice())
    }

    fn pointwise_semantics_for(&self, shader: &ShaderId) -> Option<PointwiseSemantics> {
        self.pointwise_semantics
            .iter()
            .find(|(registered, _)| registered == shader)
            .map(|(_, semantics)| *semantics)
            .or_else(|| default_pointwise_semantics(shader))
    }

    /// Explains every adjacent pair considered by the bounded pointwise fusion optimizer.
    ///
    /// A barrier is retained for each rejected pair so hosts can distinguish an intentional
    /// synchronization or semantic boundary from an optimizer that simply failed to inspect it.
    pub fn explain_pointwise_fusion(&self) -> FusionExplanation {
        let mut explanation = FusionExplanation {
            adjacent_pairs: self.pass_ids.len().saturating_sub(1),
            candidates: Vec::new(),
            barriers: Vec::new(),
        };
        for pair in self.pass_ids.windows(2) {
            match self.validate_pointwise_fusion(pair[0], pair[1]) {
                Ok(()) => explanation.candidates.push(FusionCandidate {
                    first: pair[0],
                    second: pair[1],
                }),
                Err(reason) => explanation.barriers.push(FusionBarrier {
                    first: pair[0],
                    second: pair[1],
                    reason,
                }),
            }
        }
        explanation
    }

    /// Validates whether two adjacent passes can be represented by one semantic dispatch.
    pub fn validate_pointwise_fusion(
        &self,
        first: PassId,
        second: PassId,
    ) -> Result<(), PointwiseFusionError> {
        let first_index = self
            .pass_ids
            .iter()
            .position(|pass| *pass == first)
            .ok_or(PointwiseFusionError::UnknownPass { pass: first })?;
        let second_index = self
            .pass_ids
            .iter()
            .position(|pass| *pass == second)
            .ok_or(PointwiseFusionError::UnknownPass { pass: second })?;
        if second_index != first_index + 1 {
            return Err(PointwiseFusionError::NonAdjacent { first, second });
        }

        let first_pass = match &self.passes[first_index] {
            Pass::Compute(pass) => pass,
            _ => return Err(PointwiseFusionError::NotPointwise { pass: first }),
        };
        let second_pass = match &self.passes[second_index] {
            Pass::Compute(pass) => pass,
            _ => return Err(PointwiseFusionError::NotPointwise { pass: second }),
        };
        if first_pass.reads.len() != 1
            || first_pass.writes.len() != 1
            || second_pass.reads.len() != 1
            || second_pass.writes.len() != 1
        {
            return Err(PointwiseFusionError::NotPointwise { pass: first });
        }
        if first_pass.writes[0] != second_pass.reads[0] {
            return Err(PointwiseFusionError::ResourceMismatch { first, second });
        }
        if first_pass.workgroups != second_pass.workgroups {
            return Err(PointwiseFusionError::WorkgroupMismatch { first, second });
        }

        let first_semantics = self
            .pointwise_semantics_for(&first_pass.shader)
            .ok_or_else(|| PointwiseFusionError::MissingSemantics {
                pass: first,
                shader: first_pass.shader.clone(),
            })?;
        let second_semantics = self
            .pointwise_semantics_for(&second_pass.shader)
            .ok_or_else(|| PointwiseFusionError::MissingSemantics {
                pass: second,
                shader: second_pass.shader.clone(),
            })?;
        for (pass, shader, semantics) in [
            (first, &first_pass.shader, first_semantics),
            (second, &second_pass.shader, second_semantics),
        ] {
            if semantics.barrier || semantics.side_effects {
                return Err(PointwiseFusionError::Barrier {
                    pass,
                    shader: shader.clone(),
                });
            }
            if semantics.auxiliary_resources != 0 {
                return Err(PointwiseFusionError::AuxiliaryResources {
                    pass,
                    shader: shader.clone(),
                });
            }
            if semantics.source_channels == 0
                || semantics.destination_channels == 0
                || semantics.source_channels & !0b1111 != 0
                || semantics.destination_channels & !0b1111 != 0
            {
                return Err(PointwiseFusionError::InvalidChannels {
                    pass,
                    shader: shader.clone(),
                });
            }
            if semantics.parameter_size != semantics.operation.parameter_size() {
                return Err(PointwiseFusionError::ParameterLength {
                    pass,
                    expected: semantics.operation.parameter_size(),
                    actual: semantics.parameter_size,
                });
            }
        }
        if first_semantics.alpha_behavior != second_semantics.alpha_behavior {
            return Err(PointwiseFusionError::AlphaBehaviorMismatch {
                first,
                second,
                first_behavior: first_semantics.alpha_behavior,
                second_behavior: second_semantics.alpha_behavior,
            });
        }
        if first_semantics.numeric_domain != second_semantics.numeric_domain {
            return Err(PointwiseFusionError::NumericDomainMismatch {
                first,
                second,
                first_domain: first_semantics.numeric_domain,
                second_domain: second_semantics.numeric_domain,
            });
        }
        if first_semantics.precision != second_semantics.precision {
            return Err(PointwiseFusionError::PrecisionMismatch {
                first,
                second,
                first_precision: first_semantics.precision,
                second_precision: second_semantics.precision,
            });
        }
        if first_semantics.destination_channels != second_semantics.source_channels {
            return Err(PointwiseFusionError::InvalidChannels {
                pass: second,
                shader: second_pass.shader.clone(),
            });
        }
        for (pass, shader, semantics) in [
            (first, &first_pass.shader, first_semantics),
            (second, &second_pass.shader, second_semantics),
        ] {
            let standard = PointwiseSemantics::for_operation(semantics.operation);
            if semantics.source_channels != standard.source_channels
                || semantics.destination_channels != standard.destination_channels
            {
                return Err(PointwiseFusionError::InvalidChannels {
                    pass,
                    shader: shader.clone(),
                });
            }
            if semantics.precision != standard.precision
                || semantics.alpha_behavior != standard.alpha_behavior
            {
                return Err(PointwiseFusionError::Barrier {
                    pass,
                    shader: shader.clone(),
                });
            }
        }
        let texture = |id: TextureId| {
            self.textures
                .get(id.index() as usize)
                .filter(|resource| resource.id == id)
                .or_else(|| self.textures.iter().find(|resource| resource.id == id))
                .expect("validated compute output has a texture descriptor")
        };
        let input = texture(first_pass.reads[0]);
        let intermediate = texture(first_pass.writes[0]);
        let output = texture(second_pass.writes[0]);
        let first_format = intermediate.desc.format;
        let second_format = output.desc.format;
        if first_format != second_format {
            return Err(PointwiseFusionError::FormatMismatch {
                first,
                second,
                first_format,
                second_format,
            });
        }
        if first_pass.parameters.len() != first_semantics.parameter_size {
            return Err(PointwiseFusionError::ParameterLength {
                pass: first,
                expected: first_semantics.parameter_size,
                actual: first_pass.parameters.len(),
            });
        }
        if second_pass.parameters.len() != second_semantics.parameter_size {
            return Err(PointwiseFusionError::ParameterLength {
                pass: second,
                expected: second_semantics.parameter_size,
                actual: second_pass.parameters.len(),
            });
        }
        if input.id == output.id
            || intermediate.external
            || [input, intermediate, output]
                .iter()
                .any(|resource| self.is_history_texture(resource.id))
            || self.selected_textures.contains(&intermediate.id)
            || !self.is_private_fusion_link(first, second, second_index, intermediate.id)
            || !supports_pointwise_kernel([input, intermediate, output])
        {
            return Err(PointwiseFusionError::ResourceMismatch { first, second });
        }
        let [x, y, z] = first_pass.workgroups;
        if z != 1
            || x < input.desc.extent.width.div_ceil(16)
            || y < input.desc.extent.height.div_ceil(16)
        {
            return Err(PointwiseFusionError::WorkgroupMismatch { first, second });
        }
        Ok(())
    }

    fn is_private_fusion_link(
        &self,
        first: PassId,
        second: PassId,
        second_index: usize,
        intermediate: TextureId,
    ) -> bool {
        if self
            .passes
            .iter()
            .enumerate()
            .any(|(index, pass)| index != second_index && pass_reads(pass, intermediate))
            || self.runtime_repeat_regions.iter().any(|region| {
                region
                    .initial_passes
                    .iter()
                    .chain(&region.passes)
                    .any(|&id| id == first || id == second)
            })
        {
            return false;
        }
        self.tensor_conversions.is_empty()
            || (!self
                .tensor_conversions
                .iter()
                .any(|conversion| conversion.texture == intermediate)
                && self.steps.windows(2).any(|pair| {
                    pair[0].pass_id() == Some(first) && pair[1].pass_id() == Some(second)
                }))
    }

    /// Splits the plan at external inference barriers without submitting or mapping anything.
    pub fn segments(&self) -> Vec<ExecutionSegment> {
        let mut segments = Vec::new();
        let mut gpu_start = None;

        for (index, step) in self.steps.iter().enumerate() {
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
        match &self.steps[index] {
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

    fn gpu_subplan(&self, start: usize, end: usize) -> Self {
        let mut plan = self.clone();
        plan.steps = self.steps[start..end].to_vec();
        plan.passes = plan
            .steps
            .iter()
            .filter_map(|step| match step {
                PlanStep::Pass { pass, .. } => Some(pass.clone()),
                PlanStep::TensorConversion { .. } => None,
            })
            .collect();
        plan.pass_ids = plan.steps.iter().filter_map(PlanStep::pass_id).collect();
        plan.refresh_pass_steps();
        plan
    }

    fn gpu_subplan_without_conversions(&self, start: usize, end: usize) -> Self {
        let mut plan = self.gpu_subplan(start, end);
        plan.steps
            .retain(|step| matches!(step, PlanStep::Pass { .. }));
        plan.tensor_conversions.clear();
        plan.passes = plan
            .steps
            .iter()
            .filter_map(|step| match step {
                PlanStep::Pass { pass, .. } => Some(pass.clone()),
                PlanStep::TensorConversion { .. } => None,
            })
            .collect();
        plan.pass_ids = plan.steps.iter().filter_map(PlanStep::pass_id).collect();
        plan
    }

    fn refresh_pass_steps(&mut self) {
        self.retain_parameter_slots_for_passes();
        self.steps.retain(|step| match step {
            PlanStep::Pass { pass_id, .. } => self.pass_ids.contains(pass_id),
            PlanStep::TensorConversion { .. } => true,
        });
        for step in &mut self.steps {
            let PlanStep::Pass { pass_id, pass, .. } = step else {
                continue;
            };
            if let Some(index) = self.pass_ids.iter().position(|id| id == pass_id) {
                *pass = self.passes[index].clone();
            }
        }
        self.tensor_conversions = self
            .steps
            .iter()
            .filter_map(|step| match step {
                PlanStep::TensorConversion { conversion, .. } => Some(conversion.clone()),
                PlanStep::Pass { .. } => None,
            })
            .collect();
    }

    fn retain_parameter_slots_for_passes(&mut self) {
        self.parameter_slots
            .retain(|slot| self.pass_ids.contains(&slot.pass));
    }

    /// Returns storage-buffer compute passes in plan order.
    pub fn buffer_passes(&self) -> Vec<&BufferComputePass> {
        self.passes
            .iter()
            .filter_map(|pass| match pass {
                Pass::BufferCompute(pass) => Some(pass),
                Pass::Upload { .. }
                | Pass::CopyTexture { .. }
                | Pass::BufferUpload { .. }
                | Pass::Compute(_) => None,
                Pass::MixedCompute(_)
                | Pass::IndirectBufferCompute(_)
                | Pass::ExternalInference(_) => None,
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
        let uploads = self
            .passes
            .iter_mut()
            .filter_map(|pass| match pass {
                Pass::Upload { data, .. } if !data.is_empty() => Some(std::mem::take(data)),
                Pass::BufferUpload { data, .. } if !data.is_empty() => Some(std::mem::take(data)),
                Pass::Compute(_)
                | Pass::CopyTexture { .. }
                | Pass::MixedCompute(_)
                | Pass::BufferCompute(_)
                | Pass::IndirectBufferCompute(_)
                | Pass::ExternalInference(_) => None,
                Pass::Upload { .. } => None,
                Pass::BufferUpload { .. } => None,
            })
            .collect();
        self.refresh_pass_steps();
        uploads
    }

    /// Takes the host payload for one texture upload while retaining the upload pass.
    ///
    /// This is intended for hosts that retain a reusable graph plan but keep dynamic frame
    /// payloads separately. The pass remains present with an empty payload and can be restored
    /// with [`Self::replace_upload`].
    pub fn take_upload(&mut self, texture: TextureId) -> Result<Vec<u8>, GraphError> {
        let mut payload = None;
        for pass in &mut self.passes {
            if let Pass::Upload {
                texture: upload_texture,
                data,
            } = pass
                && *upload_texture == texture
            {
                payload = Some(std::mem::take(data));
                break;
            }
        }
        if let Some(payload) = payload {
            self.refresh_pass_steps();
            Ok(payload)
        } else {
            Err(GraphError::MissingUpload { texture })
        }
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
        let mut previous = None;
        for pass in &mut self.passes {
            if let Pass::Upload {
                texture: upload_texture,
                data: payload,
            } = pass
                && *upload_texture == texture
            {
                previous = Some(std::mem::replace(payload, data));
                break;
            }
        }
        if let Some(previous) = previous {
            self.refresh_pass_steps();
            Ok(previous)
        } else {
            Err(GraphError::MissingUpload { texture })
        }
    }

    /// Returns whether a logical resource is a persistent history input.
    pub fn is_history_texture(&self, texture: TextureId) -> bool {
        self.history_textures.contains(&texture)
    }

    /// Returns adjacent, conservative candidates for pointwise pass fusion.
    ///
    /// Candidates require compatible built-in or explicitly registered semantics, a private
    /// intermediate texture and a dispatch supported by the generated RGBA8 kernel.
    pub fn pointwise_fusion_candidates(&self) -> Vec<FusionCandidate> {
        self.pass_ids
            .windows(2)
            .filter_map(|passes| {
                self.validate_pointwise_fusion(passes[0], passes[1])
                    .is_ok()
                    .then_some(FusionCandidate {
                        first: passes[0],
                        second: passes[1],
                    })
            })
            .collect()
    }

    fn register_fused_shader(&mut self, operations: &[PointwiseOperation]) -> ShaderId {
        if let Some((shader, _)) = self
            .fused_operations
            .iter()
            .find(|(_, ops)| ops == operations)
        {
            return shader.clone();
        }
        let name = fused_shader_name(operations);
        let mut shader = ShaderId::new(name.clone());
        let mut suffix = 0;
        while self.shader_source(&shader).is_some()
            || self.passes.iter().any(|pass| match pass {
                Pass::MixedCompute(compute) => compute.shader == shader,
                Pass::BufferCompute(compute) => compute.shader == shader,
                Pass::IndirectBufferCompute(compute) => compute.shader == shader,
                _ => pass_shader(pass) == Some(&shader),
            })
        {
            suffix += 1;
            shader = ShaderId::new(format!("{name}.{suffix}"));
        }
        self.shader_sources
            .push((shader.clone(), generate_fused_wgsl(operations)));
        self.fused_operations
            .push((shader.clone(), operations.to_vec()));
        shader
    }

    /// Fuses compatible adjacent semantic pointwise operations when it is safe to do so.
    ///
    /// This is an executable optimization: the returned plan contains a generated WGSL module,
    /// one dispatch instead of two, and no dependency on the intermediate texture contents.
    /// Each operation retains the rounding and clipping of its original RGBA8 output.
    /// Register custom shaders with explicit pointwise semantics to opt in.
    pub fn fuse_pointwise(&mut self) -> FusionReport {
        let explanation = self.explain_pointwise_fusion();
        let passes_before = self.passes.len();
        let mut fused_passes = 0;
        let mut fused_operations = 0;
        let mut index = 0;
        while index + 1 < self.passes.len() {
            let mut end = index + 1;
            while end < self.passes.len()
                && self
                    .validate_pointwise_fusion(self.pass_ids[end - 1], self.pass_ids[end])
                    .is_ok()
            {
                if let (Pass::Compute(first), Pass::Compute(last)) =
                    (&self.passes[index], &self.passes[end])
                    && first.reads[0] == last.writes[0]
                {
                    break;
                }
                end += 1;
            }
            if end == index + 1 {
                index += 1;
                continue;
            }

            let pass_ids = self.pass_ids[index..end].to_vec();
            let passes = self.passes[index..end].to_vec();
            let operations = passes
                .iter()
                .map(|pass| {
                    let shader = pass_shader(pass).expect("validated pointwise compute pass");
                    self.pointwise_semantics_for(shader)
                        .expect("validated pointwise semantics")
                        .operation
                })
                .collect::<Vec<_>>();
            let shader = self.register_fused_shader(&operations);
            let mut parameters = Vec::new();
            let mut labels = Vec::new();
            for pass in &passes {
                let Pass::Compute(compute) = pass else {
                    unreachable!("validated pointwise chain contains only compute passes")
                };
                labels.push(compute.label.as_str());
                parameters.extend_from_slice(&compute.parameters);
            }
            let first = match &passes[0] {
                Pass::Compute(pass) => pass,
                _ => unreachable!("validated pointwise chain starts with compute pass"),
            };
            let last = match &passes[passes.len() - 1] {
                Pass::Compute(pass) => pass,
                _ => unreachable!("validated pointwise chain ends with compute pass"),
            };
            self.passes[index] = Pass::Compute(ComputePass {
                label: labels.join(" + "),
                shader,
                reads: first.reads.clone(),
                writes: last.writes.clone(),
                workgroups: first.workgroups,
                parameters,
            });
            let mut parameter_offset = 0;
            for (source_pass_id, source_pass) in pass_ids.iter().zip(&passes) {
                for slot in self
                    .parameter_slots
                    .iter_mut()
                    .filter(|slot| slot.pass == *source_pass_id)
                {
                    slot.pass = pass_ids[0];
                    slot.byte_offset += parameter_offset;
                }
                parameter_offset += pass_parameter_len(source_pass);
            }
            self.passes.drain(index + 1..end);
            self.pass_ids.drain(index + 1..end);
            fused_passes += 1;
            fused_operations += operations.len();
            index += 1;
        }
        self.refresh_pass_steps();
        FusionReport {
            adjacent_pairs: explanation.adjacent_pairs,
            candidate_pairs: explanation.candidates.len(),
            barrier_pairs: explanation.barriers.len(),
            fused_passes,
            fused_operations,
            passes_before,
            passes_after: self.passes.len(),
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
        self.lower_tiles_with_border(output, grid, roi, fluxen_core::BorderPolicy::Clamp)
    }

    /// Lowers a plan into executable tile dispatches with an explicit border policy.
    ///
    /// The compatibility [`Self::lower_tiles`] helper uses clamp borders. Backends must consume
    /// the returned dispatch ABI through [`Backend::execute_tile_plan`]; the windows are not a
    /// request to replay a full-frame dispatch.
    pub fn lower_tiles_with_border(
        &self,
        output: TextureId,
        grid: TileGrid,
        roi: Roi,
        border_policy: fluxen_core::BorderPolicy,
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
        let mut tile_passes = Vec::new();
        for (index, pass) in self.passes.iter().enumerate() {
            let rejection = match pass {
                Pass::Upload { .. } | Pass::BufferUpload { .. } => None,
                Pass::Compute(compute) => {
                    if compute.reads.len() != 1 || compute.writes.len() != 1 {
                        Some(TilePassRejection::Unsupported)
                    } else {
                        tile_rejection_for_shader(compute.shader.as_str())
                    }
                }
                Pass::MixedCompute(_) | Pass::BufferCompute(_) | Pass::IndirectBufferCompute(_) => {
                    Some(TilePassRejection::Global)
                }
                Pass::CopyTexture { .. } => Some(TilePassRejection::Unsupported),
                Pass::ExternalInference(_) => Some(TilePassRejection::Barrier),
            };
            if let Some(reason) = rejection {
                return Err(TileLoweringError::NonTileablePass { index, reason });
            }
            if let Pass::Compute(compute) = pass {
                tile_passes.push(TilePass {
                    pass_index: index,
                    shader: compute.shader.clone(),
                    compatibility: tile_compatibility_for_pass(compute, grid.shape.halo),
                });
            }
        }
        let windows = grid.windows_for_roi(roi).map_err(TileLoweringError::Grid)?;
        let dispatches = tile_passes
            .iter()
            .flat_map(|pass| {
                windows
                    .iter()
                    .enumerate()
                    .map(move |(tile_index, window)| TileDispatch {
                        pass_index: pass.pass_index,
                        tile_index,
                        window: *window,
                        border_policy,
                        compatibility: pass.compatibility,
                        workgroups: [
                            window
                                .core
                                .width
                                .div_ceil(pass.compatibility.workgroup_size()[0]),
                            window
                                .core
                                .height
                                .div_ceil(pass.compatibility.workgroup_size()[1]),
                            1,
                        ],
                    })
            })
            .collect();
        Ok(TileExecutionPlan {
            output,
            grid,
            windows,
            pass_count: self.passes.len(),
            border_policy,
            tile_passes,
            dispatches,
        })
    }

    /// Selects a full-frame or tiled execution schedule from an output-size threshold.
    ///
    /// The policy compares the selected output texture's packed allocation size with
    /// `max_output_bytes`. A full-frame plan remains the default when it fits; otherwise the
    /// existing validated tile lowering is used. This is not a graph-wide or physical GPU memory
    /// limit. This method only selects an executable schedule and never claims that a backend can
    /// execute a tile ABI it does not advertise.
    pub fn select_execution(
        &self,
        output: TextureId,
        policy: AutoTilePolicy,
    ) -> Result<ExecutionSelection, ExecutionSelectionError> {
        let resource = self
            .textures
            .iter()
            .find(|resource| resource.id == output)
            .ok_or(ExecutionSelectionError::UnknownTexture { texture: output })?;
        let bytes = resource
            .desc
            .byte_size()
            .ok_or(ExecutionSelectionError::UnknownTextureSize { texture: output })?;
        if bytes <= policy.max_output_bytes {
            return Ok(ExecutionSelection::FullFrame);
        }
        let grid = TileGrid::new(resource.desc.extent, policy.tile_shape).map_err(|error| {
            ExecutionSelectionError::TileLowering(TileLoweringError::Grid(error))
        })?;
        self.lower_tiles_with_border(output, grid, policy.roi, policy.border_policy)
            .map(ExecutionSelection::Tiled)
            .map_err(ExecutionSelectionError::TileLowering)
    }

    /// Removes passes that cannot contribute to the requested logical output.
    ///
    /// The optimizer preserves pass order, resource descriptors, shader sources, and all
    /// dependencies of the selected output. Backends can execute the returned plan without
    /// knowing whether optimization was applied.
    pub fn optimize_for(self, output: TextureId) -> Result<(Self, OptimizationReport), GraphError> {
        self.optimize_for_outputs(&[OutputResource::Texture(output)])
    }

    /// Validates named output bindings against this immutable plan.
    pub fn validate_output_bindings(
        &self,
        bindings: &[OutputBinding],
    ) -> Result<(), OutputBindingError> {
        let mut names = HashSet::new();
        for binding in bindings {
            if binding.name.is_empty() {
                return Err(OutputBindingError::EmptyName);
            }
            if !names.insert(binding.name.as_str()) {
                return Err(OutputBindingError::DuplicateName {
                    name: binding.name.clone(),
                });
            }
            self.validate_output_resource(&binding.resource)?;
        }
        Ok(())
    }

    /// Removes passes that cannot contribute to any selected texture, buffer, or tensor output.
    ///
    /// Output selection is validated before pruning. External outputs select a named binding on
    /// a specific external pass, while the returned plan retains the complete transitive input
    /// chain for every selected resource. The existing [`Self::optimize_for`] method is a thin
    /// single-texture wrapper around this contract.
    pub fn optimize_for_outputs(
        self,
        outputs: &[OutputResource],
    ) -> Result<(Self, OptimizationReport), GraphError> {
        let (unforced_plan, _) = self
            .clone()
            .optimize_for_outputs_with_forced_runtime_passes(
                outputs,
                &HashSet::new(),
                &HashSet::new(),
            )?;
        let retained_pass_ids = unforced_plan
            .pass_ids
            .iter()
            .copied()
            .collect::<HashSet<_>>();
        let retained_runtime_regions = self
            .runtime_repeat_regions
            .iter()
            .filter(|region| {
                region
                    .initial_passes
                    .iter()
                    .chain(&region.passes)
                    .any(|pass_id| retained_pass_ids.contains(pass_id))
            })
            .collect::<Vec<_>>();
        let forced_runtime_passes = retained_runtime_regions
            .iter()
            .flat_map(|region| region.initial_passes.iter().chain(&region.passes).copied())
            .collect::<HashSet<_>>();
        let forced_runtime_conditions = retained_runtime_regions
            .iter()
            .map(|region| region.condition_buffer)
            .collect::<HashSet<_>>();
        self.optimize_for_outputs_with_forced_runtime_passes(
            outputs,
            &forced_runtime_passes,
            &forced_runtime_conditions,
        )
    }

    fn optimize_for_outputs_with_forced_runtime_passes(
        mut self,
        outputs: &[OutputResource],
        forced_runtime_passes: &HashSet<PassId>,
        forced_runtime_conditions: &HashSet<BufferId>,
    ) -> Result<(Self, OptimizationReport), GraphError> {
        if outputs.is_empty() {
            return Err(GraphError::EmptyOutputSelection);
        }
        for output in outputs {
            self.validate_output_resource_for_optimization(output)?;
        }

        let mut live_textures = HashSet::new();
        let mut live_buffers = HashSet::new();
        let mut live_tensors = HashSet::new();
        for output in outputs {
            match output {
                OutputResource::Texture(texture) => {
                    live_textures.insert(*texture);
                }
                OutputResource::Buffer(buffer) => {
                    live_buffers.insert(*buffer);
                }
                OutputResource::Tensor(tensor) => {
                    live_tensors.insert(*tensor);
                }
                OutputResource::External(external) => {
                    live_tensors.insert(external.tensor);
                }
            }
        }

        self.selected_textures = live_textures.iter().copied().collect();
        self.selected_textures
            .sort_unstable_by_key(|texture| texture.index());
        live_buffers.extend(forced_runtime_conditions.iter().copied());

        let mut keep_pass_ids = HashSet::new();
        let mut keep_step_ids = HashSet::new();
        for pass_id in forced_runtime_passes {
            if let Some(pass) = self.steps.iter().find_map(|step| match step {
                PlanStep::Pass {
                    pass_id: candidate,
                    pass,
                    ..
                } if candidate == pass_id => Some(pass),
                _ => None,
            }) {
                match pass {
                    Pass::Compute(compute) => live_textures.extend(compute.writes.iter().copied()),
                    Pass::CopyTexture { destination, .. } => {
                        live_textures.insert(*destination);
                    }
                    Pass::MixedCompute(compute) => {
                        live_textures.extend(compute.writes.iter().copied());
                        live_buffers.extend(compute.buffer_writes.iter().copied());
                    }
                    Pass::BufferCompute(compute) => {
                        live_buffers.extend(compute.writes.iter().copied())
                    }
                    Pass::IndirectBufferCompute(compute) => {
                        live_buffers.extend(compute.writes.iter().copied());
                        live_buffers.insert(compute.dispatch.buffer);
                    }
                    Pass::Upload { texture, .. } => {
                        live_textures.insert(*texture);
                    }
                    Pass::BufferUpload { buffer, .. } => {
                        live_buffers.insert(*buffer);
                    }
                    Pass::ExternalInference(_) => {}
                }
            }
        }
        for step in self.steps.iter().rev() {
            match step {
                PlanStep::TensorConversion { id, conversion } => {
                    let keep = match conversion.kind {
                        TensorConversionKind::ImageToTensor
                            if live_tensors.contains(&conversion.tensor) =>
                        {
                            live_tensors.remove(&conversion.tensor);
                            live_textures.insert(conversion.texture);
                            true
                        }
                        TensorConversionKind::TensorToImage
                            if live_textures.contains(&conversion.texture) =>
                        {
                            live_textures.remove(&conversion.texture);
                            live_tensors.insert(conversion.tensor);
                            true
                        }
                        TensorConversionKind::ImageToTensor
                        | TensorConversionKind::TensorToImage => false,
                    };
                    if keep {
                        keep_step_ids.insert(*id);
                    }
                }
                PlanStep::Pass { id, pass_id, pass } => {
                    let keep = if forced_runtime_passes.contains(pass_id) {
                        match pass {
                            Pass::Compute(compute) => {
                                for texture in &compute.writes {
                                    live_textures.remove(texture);
                                }
                                live_textures.extend(compute.reads.iter().copied());
                            }
                            Pass::CopyTexture {
                                source,
                                destination,
                            } => {
                                live_textures.remove(destination);
                                live_textures.insert(*source);
                            }
                            Pass::MixedCompute(compute) => {
                                for texture in &compute.writes {
                                    live_textures.remove(texture);
                                }
                                live_textures.extend(compute.reads.iter().copied());
                                for buffer in &compute.buffer_writes {
                                    live_buffers.remove(buffer);
                                }
                                live_buffers.extend(compute.buffer_reads.iter().copied());
                            }
                            Pass::BufferCompute(compute) => {
                                for buffer in &compute.writes {
                                    live_buffers.remove(buffer);
                                }
                                live_buffers.extend(compute.reads.iter().copied());
                            }
                            Pass::IndirectBufferCompute(compute) => {
                                for buffer in &compute.writes {
                                    live_buffers.remove(buffer);
                                }
                                live_buffers.extend(compute.reads.iter().copied());
                                live_buffers.insert(compute.dispatch.buffer);
                            }
                            Pass::Upload { texture, .. } => {
                                live_textures.insert(*texture);
                            }
                            Pass::BufferUpload { buffer, .. } => {
                                live_buffers.insert(*buffer);
                            }
                            Pass::ExternalInference(inference) => {
                                live_tensors
                                    .extend(inference.inputs.iter().map(|binding| binding.tensor));
                            }
                        }
                        true
                    } else {
                        match pass {
                            Pass::Upload { texture, .. } => live_textures.contains(texture),
                            Pass::CopyTexture {
                                source,
                                destination,
                            } => {
                                if live_textures.remove(destination) {
                                    live_textures.insert(*source);
                                    true
                                } else {
                                    false
                                }
                            }
                            Pass::BufferUpload { buffer, .. } => live_buffers.contains(buffer),
                            Pass::Compute(compute) => {
                                if compute
                                    .writes
                                    .iter()
                                    .any(|texture| live_textures.contains(texture))
                                {
                                    for texture in &compute.writes {
                                        live_textures.remove(texture);
                                    }
                                    live_textures.extend(compute.reads.iter().copied());
                                    true
                                } else {
                                    false
                                }
                            }
                            Pass::MixedCompute(compute) => {
                                let contributes_texture = compute
                                    .writes
                                    .iter()
                                    .any(|texture| live_textures.contains(texture));
                                let contributes_buffer = compute
                                    .buffer_writes
                                    .iter()
                                    .any(|buffer| live_buffers.contains(buffer));
                                if contributes_texture || contributes_buffer {
                                    for texture in &compute.writes {
                                        live_textures.remove(texture);
                                    }
                                    live_textures.extend(compute.reads.iter().copied());
                                    for buffer in &compute.buffer_writes {
                                        live_buffers.remove(buffer);
                                    }
                                    live_buffers.extend(compute.buffer_reads.iter().copied());
                                    true
                                } else {
                                    false
                                }
                            }
                            Pass::BufferCompute(compute) => {
                                if compute
                                    .writes
                                    .iter()
                                    .any(|buffer| live_buffers.contains(buffer))
                                {
                                    for buffer in &compute.writes {
                                        live_buffers.remove(buffer);
                                    }
                                    live_buffers.extend(compute.reads.iter().copied());
                                    true
                                } else {
                                    false
                                }
                            }
                            Pass::IndirectBufferCompute(compute) => {
                                if compute
                                    .writes
                                    .iter()
                                    .any(|buffer| live_buffers.contains(buffer))
                                {
                                    for buffer in &compute.writes {
                                        live_buffers.remove(buffer);
                                    }
                                    live_buffers.extend(compute.reads.iter().copied());
                                    live_buffers.insert(compute.dispatch.buffer);
                                    true
                                } else {
                                    false
                                }
                            }
                            Pass::ExternalInference(inference) => {
                                if inference
                                    .outputs
                                    .iter()
                                    .any(|binding| live_tensors.contains(&binding.tensor))
                                {
                                    for binding in &inference.outputs {
                                        live_tensors.remove(&binding.tensor);
                                    }
                                    live_tensors.extend(
                                        inference.inputs.iter().map(|binding| binding.tensor),
                                    );
                                    true
                                } else {
                                    false
                                }
                            }
                        }
                    };
                    if keep {
                        keep_step_ids.insert(*id);
                        keep_pass_ids.insert(*pass_id);
                    }
                }
            }
        }

        let original_passes = self.passes.len();
        let (passes, pass_ids): (Vec<_>, Vec<_>) = self
            .passes
            .drain(..)
            .zip(self.pass_ids.drain(..))
            .filter(|(_, pass_id)| keep_pass_ids.contains(pass_id))
            .unzip();
        self.passes = passes;
        self.pass_ids = pass_ids;
        self.steps.retain(|step| keep_step_ids.contains(&step.id()));
        self.runtime_repeat_regions.retain(|region| {
            region
                .passes
                .iter()
                .all(|pass_id| keep_pass_ids.contains(pass_id))
        });
        self.refresh_pass_steps();
        Ok((
            self,
            OptimizationReport {
                original_passes,
                retained_passes: keep_pass_ids.len(),
            },
        ))
    }

    fn validate_output_resource(&self, output: &OutputResource) -> Result<(), OutputBindingError> {
        match output {
            OutputResource::Texture(texture) => {
                if !self.textures.iter().any(|resource| resource.id == *texture) {
                    return Err(OutputBindingError::UnknownTexture { texture: *texture });
                }
                if self
                    .textures
                    .iter()
                    .find(|resource| resource.id == *texture)
                    .is_some_and(|resource| resource.external)
                    || self.texture_is_produced(*texture)
                {
                    Ok(())
                } else {
                    Err(OutputBindingError::TextureNotProduced { texture: *texture })
                }
            }
            OutputResource::Buffer(buffer) => {
                if !self.buffers.iter().any(|resource| resource.id == *buffer) {
                    return Err(OutputBindingError::UnknownBuffer { buffer: *buffer });
                }
                if self
                    .buffers
                    .iter()
                    .find(|resource| resource.id == *buffer)
                    .is_some_and(|resource| resource.external)
                    || self.buffer_is_produced(*buffer)
                {
                    Ok(())
                } else {
                    Err(OutputBindingError::BufferNotProduced { buffer: *buffer })
                }
            }
            OutputResource::Tensor(tensor) => {
                if !self.tensors.iter().any(|resource| resource.id == *tensor) {
                    return Err(OutputBindingError::UnknownTensor { tensor: *tensor });
                }
                if self
                    .tensors
                    .iter()
                    .find(|resource| resource.id == *tensor)
                    .is_some_and(|resource| resource.external)
                    || self.tensor_is_produced(*tensor)
                {
                    Ok(())
                } else {
                    Err(OutputBindingError::TensorNotProduced { tensor: *tensor })
                }
            }
            OutputResource::External(external) => {
                let Some(index) = self.pass_ids.iter().position(|id| *id == external.pass) else {
                    return Err(OutputBindingError::UnknownExternalPass {
                        pass: external.pass,
                    });
                };
                let Some(Pass::ExternalInference(pass)) = self.passes.get(index) else {
                    return Err(OutputBindingError::UnknownExternalPass {
                        pass: external.pass,
                    });
                };
                if pass.outputs.iter().any(|binding| {
                    binding.name == external.name && binding.tensor == external.tensor
                }) {
                    Ok(())
                } else {
                    Err(OutputBindingError::ExternalOutputNotFound {
                        pass: external.pass,
                        name: external.name.clone(),
                        tensor: external.tensor,
                    })
                }
            }
        }
    }

    fn validate_output_resource_for_optimization(
        &self,
        output: &OutputResource,
    ) -> Result<(), GraphError> {
        match self.validate_output_resource(output) {
            Ok(()) => Ok(()),
            Err(OutputBindingError::UnknownTexture { texture }) => {
                Err(GraphError::UnknownTexture { texture })
            }
            Err(OutputBindingError::UnknownBuffer { buffer }) => {
                Err(GraphError::UnknownBuffer { buffer })
            }
            Err(OutputBindingError::UnknownTensor { tensor }) => {
                Err(GraphError::UnknownTensor { tensor })
            }
            Err(OutputBindingError::TextureNotProduced { texture }) => {
                Err(GraphError::OutputNotProduced { texture })
            }
            Err(OutputBindingError::BufferNotProduced { buffer }) => {
                Err(GraphError::BufferOutputNotProduced { buffer })
            }
            Err(OutputBindingError::TensorNotProduced { tensor }) => {
                Err(GraphError::TensorOutputNotProduced { tensor })
            }
            Err(OutputBindingError::UnknownExternalPass { pass }) => {
                Err(GraphError::UnknownExternalPass { pass })
            }
            Err(OutputBindingError::ExternalOutputNotFound { pass, name, tensor }) => {
                Err(GraphError::ExternalOutputNotFound { pass, name, tensor })
            }
            Err(OutputBindingError::EmptyName | OutputBindingError::DuplicateName { .. }) => {
                unreachable!("resource validation does not validate binding names")
            }
        }
    }

    fn texture_is_produced(&self, texture: TextureId) -> bool {
        self.passes.iter().any(|pass| match pass {
            Pass::Upload {
                texture: written, ..
            } => *written == texture,
            Pass::Compute(compute) => compute.writes.contains(&texture),
            Pass::CopyTexture { destination, .. } => *destination == texture,
            Pass::MixedCompute(compute) => compute.writes.contains(&texture),
            Pass::BufferUpload { .. }
            | Pass::BufferCompute(_)
            | Pass::IndirectBufferCompute(_)
            | Pass::ExternalInference(_) => false,
        }) || self.tensor_conversions.iter().any(|conversion| {
            conversion.kind == TensorConversionKind::TensorToImage && conversion.texture == texture
        })
    }

    fn buffer_is_produced(&self, buffer: BufferId) -> bool {
        self.passes.iter().any(|pass| match pass {
            Pass::BufferUpload {
                buffer: written, ..
            } => *written == buffer,
            Pass::MixedCompute(compute) => compute.buffer_writes.contains(&buffer),
            Pass::BufferCompute(compute) => compute.writes.contains(&buffer),
            Pass::IndirectBufferCompute(compute) => compute.writes.contains(&buffer),
            Pass::Upload { .. }
            | Pass::CopyTexture { .. }
            | Pass::Compute(_)
            | Pass::ExternalInference(_) => false,
        })
    }

    fn tensor_is_produced(&self, tensor: TensorId) -> bool {
        self.passes.iter().any(|pass| {
            matches!(pass, Pass::ExternalInference(inference) if inference
                .outputs
                .iter()
                .any(|binding| binding.tensor == tensor))
        }) || self.tensor_conversions.iter().any(|conversion| {
            conversion.kind == TensorConversionKind::ImageToTensor && conversion.tensor == tensor
        })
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
        self.pass_ids = self
            .pass_ids
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(index, pass_id)| keep[index].then_some(pass_id))
            .collect();
        self.retain_parameter_slots_for_passes();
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
    /// parameters and declared parameter schemas, shader identities or sources, and advertised
    /// backend capabilities change.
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
        self.tensor_conversions.hash(&mut hasher);
        for pass in &self.passes {
            match pass {
                Pass::Upload { texture, data } => {
                    0_u8.hash(&mut hasher);
                    texture.hash(&mut hasher);
                    data.len().hash(&mut hasher);
                }
                Pass::CopyTexture {
                    source,
                    destination,
                } => {
                    8_u8.hash(&mut hasher);
                    source.hash(&mut hasher);
                    destination.hash(&mut hasher);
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
                Pass::IndirectBufferCompute(compute) => {
                    6_u8.hash(&mut hasher);
                    compute.label.hash(&mut hasher);
                    compute.shader.hash(&mut hasher);
                    compute.reads.hash(&mut hasher);
                    compute.writes.hash(&mut hasher);
                    compute.bindings.hash(&mut hasher);
                    compute.dispatch.hash(&mut hasher);
                    compute.parameters.hash(&mut hasher);
                }
                Pass::ExternalInference(inference) => {
                    5_u8.hash(&mut hasher);
                    inference.hash(&mut hasher);
                }
            }
        }
        for slot in &self.parameter_slots {
            slot.id.index.hash(&mut hasher);
            slot.pass.index.hash(&mut hasher);
            slot.name.hash(&mut hasher);
            slot.byte_offset.hash(&mut hasher);
            slot.value_type.hash(&mut hasher);
            slot.unit.hash(&mut hasher);
            slot.minimum_bits.hash(&mut hasher);
            slot.maximum_bits.hash(&mut hasher);
        }
        for step in &self.steps {
            match step {
                PlanStep::Pass { id, pass_id, .. } => {
                    6_u8.hash(&mut hasher);
                    id.hash(&mut hasher);
                    pass_id.hash(&mut hasher);
                }
                PlanStep::TensorConversion { id, conversion } => {
                    7_u8.hash(&mut hasher);
                    id.hash(&mut hasher);
                    conversion.hash(&mut hasher);
                }
            }
        }
        self.shader_sources.hash(&mut hasher);
        self.pointwise_semantics.hash(&mut hasher);
        self.fused_operations.hash(&mut hasher);
        self.selected_textures.hash(&mut hasher);
        self.history_textures.hash(&mut hasher);
        hasher.finish()
    }
}

fn lifetimes_overlap(left: TextureLifetime, right: TextureLifetime) -> bool {
    left.overlaps(right)
}

fn lifetime_for(
    lifetimes: &[(AllocationResource, ResourceLifetime)],
    resource: AllocationResource,
) -> ResourceLifetime {
    lifetimes
        .iter()
        .find(|(declared, _)| *declared == resource)
        .map(|(_, lifetime)| *lifetime)
        .expect("every graph resource has a lifetime report")
}

fn allocation_resource_order(resource: AllocationResource) -> (u8, u32) {
    match resource {
        AllocationResource::Texture(texture) => (0, texture.index()),
        AllocationResource::Buffer(buffer) => (1, buffer.index()),
    }
}

fn pass_shader(pass: &Pass) -> Option<&ShaderId> {
    match pass {
        Pass::Compute(compute) => Some(&compute.shader),
        Pass::Upload { .. }
        | Pass::CopyTexture { .. }
        | Pass::BufferUpload { .. }
        | Pass::MixedCompute(_)
        | Pass::BufferCompute(_)
        | Pass::IndirectBufferCompute(_)
        | Pass::ExternalInference(_) => None,
    }
}

fn pass_parameter_len(pass: &Pass) -> usize {
    match pass {
        Pass::Compute(compute) => compute.parameters.len(),
        Pass::Upload { .. }
        | Pass::CopyTexture { .. }
        | Pass::BufferUpload { .. }
        | Pass::MixedCompute(_)
        | Pass::BufferCompute(_)
        | Pass::IndirectBufferCompute(_)
        | Pass::ExternalInference(_) => 0,
    }
}

fn supports_pointwise_kernel(resources: [&TextureResource; 3]) -> bool {
    let desc = resources[0].desc;
    let layout = TextureDesc::rgba8_2d(desc.extent.width, desc.extent.height, desc.usage);
    if resources
        .iter()
        .any(|texture| !layout.has_same_layout(texture.desc))
    {
        return false;
    }
    let mut images = resources
        .iter()
        .filter_map(|texture| texture.image.as_ref());
    let Some(first) = images.next() else {
        return true;
    };
    images.all(|image| {
        image.kind == first.kind && image.color == first.color && image.channels == first.channels
    })
}

fn default_pointwise_semantics(shader: &ShaderId) -> Option<PointwiseSemantics> {
    let operation = match shader.as_str() {
        "motionforge.levels" => PointwiseOperation::Levels,
        "motionforge.exposure" => PointwiseOperation::Exposure,
        "motionforge.gamma" => PointwiseOperation::Gamma,
        _ => return None,
    };
    Some(PointwiseSemantics::for_operation(operation))
}

fn fused_shader_name(operations: &[PointwiseOperation]) -> String {
    let names = operations
        .iter()
        .map(|operation| match operation {
            PointwiseOperation::Exposure => "exposure",
            PointwiseOperation::Gamma => "gamma",
            PointwiseOperation::Levels => "levels",
            PointwiseOperation::ColorMatrix => "color-matrix",
            PointwiseOperation::Clamp => "clamp",
            PointwiseOperation::TransferFunction => "transfer-function",
        })
        .collect::<Vec<_>>();
    format!("motionforge.fused.{}", names.join("-"))
}

fn wgsl_parameter_reference(byte_offset: usize) -> String {
    let vector = byte_offset / 16;
    let component = match (byte_offset % 16) / 4 {
        0 => "x",
        1 => "y",
        2 => "z",
        3 => "w",
        _ => unreachable!("parameter offsets are aligned to f32"),
    };
    format!("params.values[{vector}].{component}")
}

fn generate_fused_wgsl(operations: &[PointwiseOperation]) -> String {
    if operations == [PointwiseOperation::Exposure, PointwiseOperation::Gamma] {
        return FUSED_EXPOSURE_GAMMA_WGSL.to_owned();
    }

    let parameter_slots = operations
        .iter()
        .map(|operation| operation.parameter_size())
        .sum::<usize>()
        .div_ceil(16)
        .max(1);
    let mut expressions = Vec::new();
    let mut parameter_offset = 0;
    for operation in operations {
        if parameter_offset != 0 {
            expressions.push("value = unpack4x8unorm(pack4x8unorm(value));".to_owned());
        }
        expressions.push(operation.wgsl_expression(parameter_offset));
        parameter_offset += operation.parameter_size();
    }
    format!(
        "struct Params {{ values: array<vec4<f32>, {parameter_slots}>, }};\n\
         @group(0) @binding(0) var input_texture: texture_2d<f32>;\n\
         @group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;\n\
         @group(0) @binding(2) var<uniform> params: Params;\n\
         @compute @workgroup_size(16, 16, 1)\n\
         fn main(@builtin(global_invocation_id) id: vec3<u32>) {{\n\
             let size = textureDimensions(input_texture);\n\
             if (id.x >= size.x || id.y >= size.y) {{ return; }}\n\
             var value = textureLoad(input_texture, vec2<i32>(id.xy), 0);\n\
            {expressions}\n\
             textureStore(output_texture, vec2<i32>(id.xy), value);\n\
         }}",
        expressions = expressions.join("\n             ")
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
    let stored = unpack4x8unorm(pack4x8unorm(vec4<f32>(exposed, pixel.a)));
    let corrected = pow(stored.rgb, vec3<f32>(1.0 / params.gamma.x));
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

/// A rejected adjacent pair and the typed reason it remains a fusion barrier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusionBarrier {
    /// Earlier pass in the immutable plan.
    pub first: PassId,
    /// Later pass consuming the earlier pass output.
    pub second: PassId,
    /// Exact semantic or topology reason fusion was rejected.
    pub reason: PointwiseFusionError,
}

/// Explainable result of inspecting a render plan for bounded semantic fusion.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FusionExplanation {
    adjacent_pairs: usize,
    candidates: Vec<FusionCandidate>,
    barriers: Vec<FusionBarrier>,
}

impl FusionExplanation {
    /// Returns the number of adjacent pass pairs inspected.
    pub const fn adjacent_pairs(&self) -> usize {
        self.adjacent_pairs
    }

    /// Returns pairs that satisfy the executable semantic fusion contract.
    pub fn candidates(&self) -> &[FusionCandidate] {
        &self.candidates
    }

    /// Returns every pair rejected by the contract with its typed reason.
    pub fn barriers(&self) -> &[FusionBarrier] {
        &self.barriers
    }
}

/// Typed reason why two render-plan passes cannot be fused as one semantic pointwise dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PointwiseFusionError {
    /// A requested pass identity is not present in this plan.
    UnknownPass {
        /// Identifier of the affected pass.
        pass: PassId,
    },
    /// The pass identities are not adjacent in execution order.
    NonAdjacent {
        /// First pass identifier in the comparison.
        first: PassId,
        /// Second pass identifier in the comparison.
        second: PassId,
    },
    /// The pass is not a single-input/single-output compute pass.
    NotPointwise {
        /// Identifier of the affected pass.
        pass: PassId,
    },
    /// The shader has no registered semantic contract.
    MissingSemantics {
        /// Identifier of the affected pass.
        pass: PassId,
        /// Logical shader identifier.
        shader: ShaderId,
    },
    /// The registered semantic contract contains a barrier or side effect.
    Barrier {
        /// Identifier of the affected pass.
        pass: PassId,
        /// Logical shader identifier.
        shader: ShaderId,
    },
    /// The operation reads auxiliary resources that the fused ABI cannot preserve.
    AuxiliaryResources {
        /// Identifier of the affected pass.
        pass: PassId,
        /// Logical shader identifier.
        shader: ShaderId,
    },
    /// The operation declares an invalid channel mask.
    InvalidChannels {
        /// Identifier of the affected pass.
        pass: PassId,
        /// Logical shader identifier.
        shader: ShaderId,
    },
    /// Adjacent operations disagree about the alpha contract.
    AlphaBehaviorMismatch {
        /// First pass identifier in the comparison.
        first: PassId,
        /// Second pass identifier in the comparison.
        second: PassId,
        /// Alpha behavior declared by the first pass.
        first_behavior: PointwiseAlphaBehavior,
        /// Alpha behavior declared by the second pass.
        second_behavior: PointwiseAlphaBehavior,
    },
    /// The operation chain changes numeric domain.
    NumericDomainMismatch {
        /// First pass identifier in the comparison.
        first: PassId,
        /// Second pass identifier in the comparison.
        second: PassId,
        /// Numeric domain declared by the first pass.
        first_domain: PointwiseNumericDomain,
        /// Numeric domain declared by the second pass.
        second_domain: PointwiseNumericDomain,
    },
    /// The operation chain changes arithmetic precision.
    PrecisionMismatch {
        /// First pass identifier in the comparison.
        first: PassId,
        /// Second pass identifier in the comparison.
        second: PassId,
        /// Arithmetic precision declared by the first pass.
        first_precision: PointwisePrecision,
        /// Arithmetic precision declared by the second pass.
        second_precision: PointwisePrecision,
    },
    /// The connected resources use different pixel formats.
    FormatMismatch {
        /// First pass identifier in the comparison.
        first: PassId,
        /// Second pass identifier in the comparison.
        second: PassId,
        /// Pixel format associated with the first pass.
        first_format: PixelFormat,
        /// Pixel format associated with the second pass.
        second_format: PixelFormat,
    },
    /// The pair lacks a private intermediate or requires an unsupported texture layout.
    ResourceMismatch {
        /// First pass identifier in the comparison.
        first: PassId,
        /// Second pass identifier in the comparison.
        second: PassId,
    },
    /// The workgroup shapes differ or cannot cover the target with the generated kernel.
    WorkgroupMismatch {
        /// First pass identifier in the comparison.
        first: PassId,
        /// Second pass identifier in the comparison.
        second: PassId,
    },
    /// The declared parameter ABI does not match the supplied payload.
    ParameterLength {
        /// Identifier of the affected pass.
        pass: PassId,
        /// Required parameter payload byte length.
        expected: usize,
        /// Provided parameter payload byte length.
        actual: usize,
    },
}

impl fmt::Display for PointwiseFusionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownPass { pass } => write!(formatter, "unknown fusion pass {pass:?}"),
            Self::NonAdjacent { first, second } => {
                write!(
                    formatter,
                    "fusion passes {first:?} and {second:?} are not adjacent"
                )
            }
            Self::NotPointwise { pass } => write!(formatter, "pass {pass:?} is not pointwise"),
            Self::MissingSemantics { pass, shader } => write!(
                formatter,
                "pointwise semantics are not registered for {shader:?} on {pass:?}"
            ),
            Self::Barrier { pass, shader } => {
                write!(
                    formatter,
                    "shader {shader:?} on {pass:?} is a fusion barrier"
                )
            }
            Self::AuxiliaryResources { pass, shader } => write!(
                formatter,
                "shader {shader:?} on {pass:?} uses auxiliary resources"
            ),
            Self::InvalidChannels { pass, shader } => write!(
                formatter,
                "shader {shader:?} on {pass:?} declares invalid channel masks"
            ),
            Self::AlphaBehaviorMismatch { first, second, .. } => write!(
                formatter,
                "fusion passes {first:?} and {second:?} disagree about alpha behavior"
            ),
            Self::NumericDomainMismatch { first, second, .. } => write!(
                formatter,
                "fusion passes {first:?} and {second:?} use different numeric domains"
            ),
            Self::PrecisionMismatch { first, second, .. } => write!(
                formatter,
                "fusion passes {first:?} and {second:?} use different arithmetic precision"
            ),
            Self::FormatMismatch { first, second, .. } => write!(
                formatter,
                "fusion passes {first:?} and {second:?} use incompatible texture formats"
            ),
            Self::ResourceMismatch { first, second } => write!(
                formatter,
                "fusion passes {first:?} and {second:?} require a private intermediate and compatible RGBA8 textures"
            ),
            Self::WorkgroupMismatch { first, second } => write!(
                formatter,
                "fusion passes {first:?} and {second:?} require matching workgroups covering the target"
            ),
            Self::ParameterLength {
                pass,
                expected,
                actual,
            } => write!(
                formatter,
                "fusion pass {pass:?} has {actual} parameter bytes, expected {expected}"
            ),
        }
    }
}

impl Error for PointwiseFusionError {}

/// Summary of executable pointwise fusion performed on a render plan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FusionReport {
    /// Number of adjacent pass pairs inspected before mutation.
    pub adjacent_pairs: usize,
    /// Number of pairs that satisfied the bounded fusion contract.
    pub candidate_pairs: usize,
    /// Number of pairs retained as barriers.
    pub barrier_pairs: usize,
    /// Number of adjacent pass groups replaced by fused dispatches.
    pub fused_passes: usize,
    /// Number of semantic operations represented by the fused dispatches.
    pub fused_operations: usize,
    /// Number of passes before fusion.
    pub passes_before: usize,
    /// Number of passes after fusion.
    pub passes_after: usize,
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

/// Output-size threshold used by [`RenderPlan::select_execution`] to choose a schedule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutoTilePolicy {
    /// Maximum packed output allocation that may use the full-frame path.
    ///
    /// This does not bound graph-wide allocations, staging memory, or physical GPU memory.
    pub max_output_bytes: usize,
    /// Core tile dimensions and halo used when the output exceeds the threshold.
    pub tile_shape: TileShape,
    /// Region that must be produced by a tiled execution.
    pub roi: Roi,
    /// Border behavior carried into every tile dispatch.
    pub border_policy: BorderPolicy,
}

impl AutoTilePolicy {
    /// Creates a policy with a positive full-frame output-size threshold.
    pub fn new(
        max_output_bytes: usize,
        tile_shape: TileShape,
        roi: Roi,
        border_policy: BorderPolicy,
    ) -> Result<Self, AutoTilePolicyError> {
        if max_output_bytes == 0 {
            return Err(AutoTilePolicyError::ZeroOutputLimit);
        }
        Ok(Self {
            max_output_bytes,
            tile_shape,
            roi,
            border_policy,
        })
    }
}

/// Invalid automatic tile policy configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoTilePolicyError {
    /// A zero output-size threshold is rejected explicitly.
    ZeroOutputLimit,
}

impl fmt::Display for AutoTilePolicyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroOutputLimit => {
                formatter.write_str("automatic tile output-size limit is zero")
            }
        }
    }
}

impl Error for AutoTilePolicyError {}

/// Schedule selected by the automatic full-frame/tiled policy.
#[derive(Clone, Debug, PartialEq)]
pub enum ExecutionSelection {
    /// The output fits the configured budget and can use ordinary plan execution.
    FullFrame,
    /// The output exceeds the budget and has a validated tile ABI schedule.
    Tiled(TileExecutionPlan),
}

/// Typed failure while selecting an automatic execution schedule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutionSelectionError {
    /// The selected output is not part of the render plan.
    UnknownTexture {
        /// Identifier of the affected texture.
        texture: TextureId,
    },
    /// The descriptor cannot provide a checked packed-size estimate.
    UnknownTextureSize {
        /// Identifier of the affected texture.
        texture: TextureId,
    },
    /// The plan cannot be lowered into the requested tile ABI.
    TileLowering(TileLoweringError),
}

impl fmt::Display for ExecutionSelectionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownTexture { texture } => {
                write!(formatter, "unknown execution output {texture:?}")
            }
            Self::UnknownTextureSize { texture } => {
                write!(
                    formatter,
                    "execution output {texture:?} has no checked byte size"
                )
            }
            Self::TileLowering(error) => {
                write!(formatter, "automatic tile lowering failed: {error}")
            }
        }
    }
}

impl Error for ExecutionSelectionError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::TileLowering(error) => Some(error),
            Self::UnknownTexture { .. } | Self::UnknownTextureSize { .. } => None,
        }
    }
}

/// A backend-neutral lowered tile schedule for one render-plan output.
#[derive(Clone, Debug, PartialEq)]
pub struct TileExecutionPlan {
    output: TextureId,
    grid: TileGrid,
    windows: Vec<TileWindow>,
    pass_count: usize,
    border_policy: fluxen_core::BorderPolicy,
    tile_passes: Vec<TilePass>,
    dispatches: Vec<TileDispatch>,
}

/// Compatibility class and ABI width for one executable tile pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TilePassCompatibility {
    /// A pass reads and writes one pixel independently of neighboring pixels.
    Pointwise {
        /// Number of threads per workgroup along each axis.
        workgroup_size: [u32; 3],
    },
    /// A pass reads a bounded neighborhood around each output pixel.
    HaloAware {
        /// Threads per tile workgroup.
        workgroup_size: [u32; 3],
        /// Radius of the neighborhood required by the shader.
        halo: u32,
    },
}

impl TilePassCompatibility {
    /// Returns the threads per tile workgroup declared by the ABI.
    pub const fn workgroup_size(self) -> [u32; 3] {
        match self {
            Self::Pointwise { workgroup_size } | Self::HaloAware { workgroup_size, .. } => {
                workgroup_size
            }
        }
    }

    /// Returns the neighborhood radius required by the tile shader.
    pub const fn halo_radius(self) -> u32 {
        match self {
            Self::Pointwise { .. } => 0,
            Self::HaloAware { halo, .. } => halo,
        }
    }
}

/// One pass selected for executable tiled dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TilePass {
    /// Zero-based index into [`RenderPlan::passes`].
    pub pass_index: usize,
    /// Logical shader identity declared by the pass.
    pub shader: ShaderId,
    /// Validated tile ABI compatibility.
    pub compatibility: TilePassCompatibility,
}

/// Complete backend-neutral ABI for one tile dispatch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileDispatch {
    pass_index: usize,
    tile_index: usize,
    window: TileWindow,
    border_policy: fluxen_core::BorderPolicy,
    compatibility: TilePassCompatibility,
    workgroups: [u32; 3],
}

impl TileDispatch {
    /// Returns the pass index in the immutable render plan.
    pub const fn pass_index(self) -> usize {
        self.pass_index
    }

    /// Returns the deterministic row-major tile index.
    pub const fn tile_index(self) -> usize {
        self.tile_index
    }

    /// Returns the explicit core/source/halo window.
    pub const fn window(self) -> TileWindow {
        self.window
    }

    /// Returns the border policy that the shader ABI must apply.
    pub const fn border_policy(self) -> fluxen_core::BorderPolicy {
        self.border_policy
    }

    /// Returns the validated compatibility class.
    pub const fn compatibility(self) -> TilePassCompatibility {
        self.compatibility
    }

    /// Returns the dispatch dimensions for the tile core.
    pub const fn workgroups(self) -> [u32; 3] {
        self.workgroups
    }
}

/// Reason a pass cannot be lowered as an independent tile operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TilePassRejection {
    /// The pass requires whole-image or cross-tile state.
    Global,
    /// The pass crosses an ordering or ownership boundary.
    Barrier,
    /// The pass has no declared tile-coordinate ABI.
    Unsupported,
}

/// Validation failures for an executable tile schedule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TilePlanError {
    /// The schedule refers to an output that is not part of the render plan.
    UnknownOutput {
        /// Identifier of the affected texture.
        texture: TextureId,
    },
    /// The schedule was built for a different number of plan passes.
    PassCountMismatch {
        /// Required number of plan passes.
        expected: usize,
        /// Provided number of plan passes.
        actual: usize,
    },
    /// A tile pass refers to a pass outside the render plan.
    UnknownPass {
        /// Zero-based index of the pass in the render plan.
        pass_index: usize,
    },
    /// A tile pass points at a pass that cannot be dispatched independently.
    NonTileablePass {
        /// Zero-based index of the pass in the render plan.
        pass_index: usize,
    },
    /// The schedule contains an unexpected number of explicit dispatches.
    DispatchCountMismatch {
        /// Required number of dispatches.
        expected: usize,
        /// Provided number of dispatches.
        actual: usize,
    },
    /// A dispatch refers to a window outside the selected window list.
    TileIndexOutOfRange {
        /// Zero-based index of the dispatch in the tile schedule.
        dispatch: usize,
        /// Index of the tile window in the selected window list.
        tile_index: usize,
    },
    /// A window does not match the grid's canonical core, source, or padding.
    WindowMismatch {
        /// Zero-based index of the dispatch in the tile schedule.
        dispatch: usize,
        /// Index of the tile window in the selected window list.
        tile_index: usize,
    },
    /// A dispatch does not use the pass compatibility class declared by lowering.
    CompatibilityMismatch {
        /// Zero-based index of the dispatch in the tile schedule.
        dispatch: usize,
        /// Zero-based index of the pass in the render plan.
        pass_index: usize,
    },
    /// A dispatch does not use the schedule's explicit border policy.
    BorderPolicyMismatch {
        /// Zero-based index of the dispatch in the tile schedule.
        dispatch: usize,
    },
    /// A dispatch does not use the ABI workgroup dimensions derived from its core.
    WorkgroupsMismatch {
        /// Zero-based index of the dispatch in the tile schedule.
        dispatch: usize,
    },
    /// A halo-aware pass was lowered with insufficient source overlap.
    InsufficientHalo {
        /// Zero-based pass index in the render plan.
        pass_index: usize,
        /// Neighborhood radius required by the shader ABI.
        required: u32,
        /// Halo supplied by the tile grid.
        actual: u32,
    },
    /// Dispatches are not ordered pass-major and row-major.
    NonDeterministicOrder {
        /// Zero-based index of the dispatch in the tile schedule.
        dispatch: usize,
    },
}

impl fmt::Display for TilePlanError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownOutput { texture } => write!(formatter, "unknown tile output {texture:?}"),
            Self::PassCountMismatch { expected, actual } => write!(
                formatter,
                "tile plan contains {actual} passes, expected {expected}"
            ),
            Self::UnknownPass { pass_index } => {
                write!(formatter, "tile plan references unknown pass {pass_index}")
            }
            Self::NonTileablePass { pass_index } => {
                write!(formatter, "pass {pass_index} is not tileable")
            }
            Self::DispatchCountMismatch { expected, actual } => write!(
                formatter,
                "tile plan contains {actual} dispatches, expected {expected}"
            ),
            Self::TileIndexOutOfRange {
                dispatch,
                tile_index,
            } => write!(
                formatter,
                "dispatch {dispatch} references unknown tile {tile_index}"
            ),
            Self::WindowMismatch {
                dispatch,
                tile_index,
            } => write!(
                formatter,
                "dispatch {dispatch} does not match tile window {tile_index}"
            ),
            Self::CompatibilityMismatch {
                dispatch,
                pass_index,
            } => write!(
                formatter,
                "dispatch {dispatch} does not match tile pass {pass_index} compatibility"
            ),
            Self::BorderPolicyMismatch { dispatch } => {
                write!(
                    formatter,
                    "dispatch {dispatch} changes the tile border policy"
                )
            }
            Self::WorkgroupsMismatch { dispatch } => {
                write!(formatter, "dispatch {dispatch} has invalid tile workgroups")
            }
            Self::InsufficientHalo {
                pass_index,
                required,
                actual,
            } => write!(
                formatter,
                "tile pass {pass_index} requires halo {required}, grid provides {actual}"
            ),
            Self::NonDeterministicOrder { dispatch } => {
                write!(
                    formatter,
                    "dispatch {dispatch} is out of deterministic tile order"
                )
            }
        }
    }
}

impl Error for TilePlanError {}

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

    /// Returns the explicit border policy carried by every dispatch.
    pub const fn border_policy(&self) -> fluxen_core::BorderPolicy {
        self.border_policy
    }

    /// Returns compatible compute passes in plan order.
    pub fn tile_passes(&self) -> &[TilePass] {
        &self.tile_passes
    }

    /// Returns executable dispatches in pass-major, row-major order.
    pub fn dispatches(&self) -> &[TileDispatch] {
        &self.dispatches
    }

    /// Returns the number of passes a tile-aware backend must lower per window.
    pub const fn pass_count(&self) -> usize {
        self.pass_count
    }

    /// Validates every explicit tile window and dispatch ABI against a render plan.
    pub fn validate(&self, plan: &RenderPlan) -> Result<(), TilePlanError> {
        if !plan
            .textures
            .iter()
            .any(|resource| resource.id == self.output)
        {
            return Err(TilePlanError::UnknownOutput {
                texture: self.output,
            });
        }
        if self.pass_count != plan.passes.len() {
            return Err(TilePlanError::PassCountMismatch {
                expected: plan.passes.len(),
                actual: self.pass_count,
            });
        }

        let mut previous_tile_index = None;
        for (tile_index, window) in self.windows.iter().enumerate() {
            let expected =
                self.grid
                    .window(window.coord)
                    .map_err(|_| TilePlanError::WindowMismatch {
                        dispatch: tile_index,
                        tile_index,
                    })?;
            if *window != expected {
                return Err(TilePlanError::WindowMismatch {
                    dispatch: tile_index,
                    tile_index,
                });
            }
            let linear_index = u64::from(window.coord.y)
                .saturating_mul(u64::from(self.grid.columns()))
                .saturating_add(u64::from(window.coord.x));
            if previous_tile_index.is_some_and(|previous| linear_index <= previous) {
                return Err(TilePlanError::NonDeterministicOrder {
                    dispatch: tile_index,
                });
            }
            previous_tile_index = Some(linear_index);
        }

        let mut tile_pass_positions = HashMap::new();
        for (position, tile_pass) in self.tile_passes.iter().enumerate() {
            if tile_pass_positions
                .insert(tile_pass.pass_index, position)
                .is_some()
            {
                return Err(TilePlanError::NonDeterministicOrder { dispatch: position });
            }
            let Some(pass) = plan.passes.get(tile_pass.pass_index) else {
                return Err(TilePlanError::UnknownPass {
                    pass_index: tile_pass.pass_index,
                });
            };
            let Pass::Compute(compute) = pass else {
                return Err(TilePlanError::NonTileablePass {
                    pass_index: tile_pass.pass_index,
                });
            };
            if compute.shader != tile_pass.shader {
                return Err(TilePlanError::CompatibilityMismatch {
                    dispatch: position,
                    pass_index: tile_pass.pass_index,
                });
            }
            if let TilePassCompatibility::HaloAware { halo, .. } = tile_pass.compatibility
                && self.grid.shape.halo < halo
            {
                return Err(TilePlanError::InsufficientHalo {
                    pass_index: tile_pass.pass_index,
                    required: halo,
                    actual: self.grid.shape.halo,
                });
            }
        }

        for (pass_index, pass) in plan.passes.iter().enumerate() {
            match pass {
                Pass::Upload { .. } | Pass::BufferUpload { .. } => {}
                Pass::CopyTexture { .. } => {
                    return Err(TilePlanError::NonTileablePass { pass_index });
                }
                Pass::Compute(_) if tile_pass_positions.contains_key(&pass_index) => {}
                Pass::Compute(_)
                | Pass::MixedCompute(_)
                | Pass::BufferCompute(_)
                | Pass::IndirectBufferCompute(_)
                | Pass::ExternalInference(_) => {
                    return Err(TilePlanError::NonTileablePass { pass_index });
                }
            }
        }

        let expected_dispatches = self.tile_passes.len().saturating_mul(self.windows.len());
        if self.dispatches.len() != expected_dispatches {
            return Err(TilePlanError::DispatchCountMismatch {
                expected: expected_dispatches,
                actual: self.dispatches.len(),
            });
        }
        for (dispatch_index, dispatch) in self.dispatches.iter().enumerate() {
            let Some(tile_pass_position) = tile_pass_positions.get(&dispatch.pass_index) else {
                return Err(TilePlanError::UnknownPass {
                    pass_index: dispatch.pass_index,
                });
            };
            let expected_pass = self.tile_passes[*tile_pass_position].pass_index;
            let expected_tile_index = if self.windows.is_empty() {
                0
            } else {
                dispatch_index % self.windows.len()
            };
            let expected_pass_position = if self.windows.is_empty() {
                0
            } else {
                dispatch_index / self.windows.len()
            };
            if expected_pass_position >= self.tile_passes.len()
                || expected_pass != self.tile_passes[expected_pass_position].pass_index
                || dispatch.tile_index != expected_tile_index
            {
                return Err(TilePlanError::NonDeterministicOrder {
                    dispatch: dispatch_index,
                });
            }
            if dispatch.tile_index >= self.windows.len() {
                return Err(TilePlanError::TileIndexOutOfRange {
                    dispatch: dispatch_index,
                    tile_index: dispatch.tile_index,
                });
            }
            let expected_window = self.windows[dispatch.tile_index];
            if dispatch.window != expected_window {
                return Err(TilePlanError::WindowMismatch {
                    dispatch: dispatch_index,
                    tile_index: dispatch.tile_index,
                });
            }
            let tile_pass = &self.tile_passes[*tile_pass_position];
            if dispatch.compatibility != tile_pass.compatibility {
                return Err(TilePlanError::CompatibilityMismatch {
                    dispatch: dispatch_index,
                    pass_index: dispatch.pass_index,
                });
            }
            if dispatch.border_policy != self.border_policy {
                return Err(TilePlanError::BorderPolicyMismatch {
                    dispatch: dispatch_index,
                });
            }
            let workgroup_size = tile_pass.compatibility.workgroup_size();
            let expected_workgroups = [
                expected_window.core.width.div_ceil(workgroup_size[0]),
                expected_window.core.height.div_ceil(workgroup_size[1]),
                1,
            ];
            if dispatch.workgroups != expected_workgroups {
                return Err(TilePlanError::WorkgroupsMismatch {
                    dispatch: dispatch_index,
                });
            }
        }
        Ok(())
    }
}

/// Errors returned while lowering a render plan into tile windows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TileLoweringError {
    /// The requested output does not belong to the plan.
    UnknownTexture {
        /// Identifier of the affected texture.
        texture: TextureId,
    },
    /// The tile grid and logical resource describe different extents.
    ExtentMismatch {
        /// Required extent.
        expected: Extent,
        /// Provided extent.
        actual: Extent,
    },
    /// The tile grid rejected the requested ROI.
    Grid(TileGridError),
    /// A pass in the plan has no safe tile lowering.
    NonTileablePass {
        /// Zero-based pass index in execution order.
        index: usize,
        /// Why the pass must remain full-frame.
        reason: TilePassRejection,
    },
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
            Self::NonTileablePass { index, reason } => {
                write!(formatter, "pass {index} is not tileable: {reason:?}")
            }
        }
    }
}

fn tile_rejection_for_shader(shader: &str) -> Option<TilePassRejection> {
    if shader.starts_with("motionforge.tileable.")
        || matches!(
            shader,
            "motionforge.gaussian.horizontal" | "motionforge.gaussian.vertical"
        )
    {
        None
    } else if shader.starts_with("motionforge.global.") {
        Some(TilePassRejection::Global)
    } else if shader.starts_with("motionforge.barrier.") {
        Some(TilePassRejection::Barrier)
    } else {
        Some(TilePassRejection::Unsupported)
    }
}

fn tile_compatibility_for_pass(pass: &ComputePass, grid_halo: u32) -> TilePassCompatibility {
    if matches!(
        pass.shader.as_str(),
        "motionforge.gaussian.horizontal" | "motionforge.gaussian.vertical"
    ) {
        let radius = pass
            .parameters
            .get(8..12)
            .and_then(|bytes| bytes.try_into().ok())
            .map(u32::from_ne_bytes)
            .unwrap_or(grid_halo);
        return TilePassCompatibility::HaloAware {
            workgroup_size: [16, 16, 1],
            halo: radius,
        };
    }
    tile_compatibility_for_shader(pass.shader.as_str(), grid_halo)
}

fn tile_compatibility_for_shader(shader: &str, grid_halo: u32) -> TilePassCompatibility {
    if let Some(suffix) = shader.strip_prefix("motionforge.tileable.halo") {
        let required_halo = if let Some(suffix) = suffix.strip_prefix('.') {
            suffix
                .split('.')
                .next()
                .and_then(|value| (!value.is_empty()).then_some(value))
                .and_then(|value| value.parse::<u32>().ok())
                .unwrap_or(grid_halo)
        } else {
            let digit_count = suffix.bytes().take_while(u8::is_ascii_digit).count();
            suffix
                .get(..digit_count)
                .and_then(|value| value.parse::<u32>().ok())
                .unwrap_or(grid_halo)
        };
        TilePassCompatibility::HaloAware {
            workgroup_size: [16, 16, 1],
            halo: required_halo,
        }
    } else {
        TilePassCompatibility::Pointwise {
            workgroup_size: [16, 16, 1],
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

fn validate_tensor_conversion_contract(
    conversion: &TensorConversionPass,
    texture_desc: TextureDesc,
    tensor_desc: &TensorDescriptor,
) -> Result<(), TensorConversionExecutionError> {
    if texture_desc.dimension != ResourceDimension::D2 {
        return Err(
            TensorConversionExecutionError::UnsupportedTextureDimension {
                texture: conversion.texture,
                actual: texture_desc.dimension,
            },
        );
    }
    match texture_desc.format {
        PixelFormat::Rgba8
        | PixelFormat::Rgba16
        | PixelFormat::Rgba16Float
        | PixelFormat::Rgba32Float => {}
        PixelFormat::R16Float | PixelFormat::R32Float => {
            return Err(TensorConversionExecutionError::UnsupportedTextureFormat {
                texture: conversion.texture,
                format: texture_desc.format,
            });
        }
    }
    tensor_desc
        .validate()
        .map_err(TensorConversionExecutionError::InvalidTensorDescriptor)?;
    let (tensor_extent, channels) = tensor_image_extent_for_conversion(tensor_desc)?;
    if channels != 4 {
        return Err(TensorConversionExecutionError::UnsupportedChannelCount { channels });
    }
    if texture_desc.extent != tensor_extent {
        return Err(TensorConversionExecutionError::ExtentMismatch {
            image: texture_desc.extent,
            tensor: tensor_extent,
        });
    }
    let required_usage = match conversion.kind {
        TensorConversionKind::ImageToTensor => TextureUsage::COPY_SRC,
        TensorConversionKind::TensorToImage => TextureUsage::COPY_DST,
    };
    if !texture_desc.usage.contains(required_usage) {
        return Err(TensorConversionExecutionError::MissingTextureUsage {
            texture: conversion.texture,
            required: required_usage,
        });
    }
    let expected_placement = match conversion.kind {
        TensorConversionKind::ImageToTensor => TensorConversionPlacement::HostStaging {
            readback_copies: 1,
            upload_copies: 0,
        },
        TensorConversionKind::TensorToImage => TensorConversionPlacement::HostStaging {
            readback_copies: 0,
            upload_copies: 1,
        },
    };
    if conversion.placement != expected_placement {
        return Err(TensorConversionExecutionError::InvalidPlacement {
            kind: conversion.kind,
            placement: conversion.placement,
        });
    }
    Ok(())
}

fn tensor_image_extent_for_conversion(
    descriptor: &TensorDescriptor,
) -> Result<(Extent, usize), TensorConversionExecutionError> {
    let TensorShape::Static(shape) = &descriptor.shape else {
        return Err(TensorConversionExecutionError::InvalidTensorDescriptor(
            TensorDescriptorError::SymbolicShapeUnsupported,
        ));
    };
    let (width, height, channels) = match descriptor.layout {
        TensorLayout::CHW if shape.len() == 3 => (shape[2], shape[1], shape[0]),
        TensorLayout::HWC if shape.len() == 3 => (shape[1], shape[0], shape[2]),
        TensorLayout::NCHW if shape.len() == 4 && shape[0] == 1 => (shape[3], shape[2], shape[1]),
        TensorLayout::NHWC if shape.len() == 4 && shape[0] == 1 => (shape[2], shape[1], shape[3]),
        _ => {
            return Err(TensorConversionExecutionError::UnsupportedTensorLayout {
                layout: descriptor.layout.clone(),
            });
        }
    };
    let width = u32::try_from(width).map_err(|_| {
        TensorConversionExecutionError::InvalidTensorDescriptor(TensorDescriptorError::SizeOverflow)
    })?;
    let height = u32::try_from(height).map_err(|_| {
        TensorConversionExecutionError::InvalidTensorDescriptor(TensorDescriptorError::SizeOverflow)
    })?;
    Ok((
        Extent {
            width,
            height,
            depth: 1,
        },
        channels,
    ))
}

/// A mutable builder for graph-local resources and passes.
#[derive(Default)]
pub struct RenderGraph {
    graph_id: u64,
    textures: Vec<TextureResource>,
    buffers: Vec<BufferResource>,
    tensors: Vec<TensorResource>,
    passes: Vec<Pass>,
    parameter_slots: Vec<GraphParameterSlot>,
    steps: Vec<PlanStep>,
    tensor_conversions: Vec<TensorConversionPass>,
    shader_sources: Vec<(ShaderId, String)>,
    pointwise_semantics: Vec<(ShaderId, PointwiseSemantics)>,
    history_textures: Vec<TextureId>,
    runtime_repeat_regions: Vec<RuntimeRepeatRegion>,
}

// Every public RenderGraph mutator appends to one or more of these collections. Keeping their
// lengths avoids cloning already-declared passes and owned upload payloads for each node.
#[derive(Clone, Copy)]
struct GraphCheckpoint {
    graph_id: u64,
    texture_count: usize,
    buffer_count: usize,
    tensor_count: usize,
    pass_count: usize,
    parameter_slot_count: usize,
    step_count: usize,
    tensor_conversion_count: usize,
    shader_source_count: usize,
    pointwise_semantics_count: usize,
    history_texture_count: usize,
    runtime_repeat_region_count: usize,
}

impl GraphCheckpoint {
    fn capture(graph: &RenderGraph) -> Self {
        Self {
            graph_id: graph.graph_id,
            texture_count: graph.textures.len(),
            buffer_count: graph.buffers.len(),
            tensor_count: graph.tensors.len(),
            pass_count: graph.passes.len(),
            parameter_slot_count: graph.parameter_slots.len(),
            step_count: graph.steps.len(),
            tensor_conversion_count: graph.tensor_conversions.len(),
            shader_source_count: graph.shader_sources.len(),
            pointwise_semantics_count: graph.pointwise_semantics.len(),
            history_texture_count: graph.history_textures.len(),
            runtime_repeat_region_count: graph.runtime_repeat_regions.len(),
        }
    }

    fn restore(self, graph: &mut RenderGraph) {
        graph.graph_id = self.graph_id;
        graph.textures.truncate(self.texture_count);
        graph.buffers.truncate(self.buffer_count);
        graph.tensors.truncate(self.tensor_count);
        graph.passes.truncate(self.pass_count);
        graph.parameter_slots.truncate(self.parameter_slot_count);
        graph.steps.truncate(self.step_count);
        graph
            .tensor_conversions
            .truncate(self.tensor_conversion_count);
        graph.shader_sources.truncate(self.shader_source_count);
        graph
            .pointwise_semantics
            .truncate(self.pointwise_semantics_count);
        graph.history_textures.truncate(self.history_texture_count);
        graph
            .runtime_repeat_regions
            .truncate(self.runtime_repeat_region_count);
    }
}

impl RenderGraph {
    /// Creates an empty graph.
    pub const fn new() -> Self {
        Self {
            graph_id: 0,
            textures: Vec::new(),
            buffers: Vec::new(),
            tensors: Vec::new(),
            passes: Vec::new(),
            parameter_slots: Vec::new(),
            steps: Vec::new(),
            tensor_conversions: Vec::new(),
            shader_sources: Vec::new(),
            pointwise_semantics: Vec::new(),
            history_textures: Vec::new(),
            runtime_repeat_regions: Vec::new(),
        }
    }

    /// Registers a validated compute region for executor-controlled repetition.
    pub fn register_runtime_repeat_region(
        &mut self,
        region: RuntimeRepeatRegion,
    ) -> Result<(), GraphError> {
        if region.initial_passes.is_empty()
            || region.passes.is_empty()
            || region.rounds_per_chunk == 0
            || region.chunks_per_submission == 0
            || region.maximum_repeats == 0
            || self
                .runtime_repeat_regions
                .iter()
                .any(|existing| existing.condition_buffer == region.condition_buffer)
        {
            return Err(GraphError::InvalidRuntimeRepeatRegion);
        }
        let condition = self
            .buffers
            .get(region.condition_buffer.index() as usize)
            .filter(|buffer| buffer.id == region.condition_buffer)
            .ok_or(GraphError::UnknownBuffer {
                buffer: region.condition_buffer,
            })?;
        if region
            .condition_offset
            .checked_add(4)
            .is_none_or(|end| end > condition.desc.size)
        {
            return Err(GraphError::InvalidRuntimeRepeatRegion);
        }
        if region
            .initial_passes
            .iter()
            .chain(&region.passes)
            .any(|pass_id| {
                pass_id.graph_id != self.ensure_graph_id()
                    || pass_id.index as usize >= self.passes.len()
            })
        {
            return Err(GraphError::InvalidRuntimeRepeatRegion);
        }
        let initial_indices = region
            .initial_passes
            .iter()
            .map(|pass| pass.index as usize)
            .collect::<Vec<_>>();
        let repeat_indices = region
            .passes
            .iter()
            .map(|pass| pass.index as usize)
            .collect::<Vec<_>>();
        if !initial_indices.windows(2).all(|pair| pair[0] < pair[1])
            || !repeat_indices.windows(2).all(|pair| pair[0] < pair[1])
        {
            return Err(GraphError::InvalidRuntimeRepeatRegion);
        }
        let initial_end = *initial_indices.last().expect("nonempty initial pass list");
        let repeat_start = *repeat_indices.first().expect("nonempty repeat pass list");
        if initial_end.checked_add(1) != Some(repeat_start) {
            return Err(GraphError::InvalidRuntimeRepeatRegion);
        }
        if self.runtime_repeat_regions.last().is_some_and(|previous| {
            let previous_repeat_end = previous
                .passes
                .iter()
                .map(|pass| pass.index as usize)
                .max()
                .expect("registered runtime region has repeat passes");
            let next_initial_start = initial_indices[0];
            previous_repeat_end >= next_initial_start
        }) {
            return Err(GraphError::InvalidRuntimeRepeatRegion);
        }
        self.runtime_repeat_regions.push(region);
        Ok(())
    }

    /// Declares one finite F32 field in a compute pass as frame-varying.
    ///
    /// The field must be four-byte aligned, lie within the pass's existing parameter payload,
    /// and not overlap another declared slot. This does not change the pass ABI or allocate
    /// resources. The returned ID is local to this graph and is not suitable for persistence.
    pub fn register_f32_parameter(
        &mut self,
        pass: PassId,
        name: impl Into<String>,
        byte_offset: usize,
        minimum: f32,
        maximum: f32,
        unit: impl Into<String>,
    ) -> Result<GraphParameterId, GraphParameterError> {
        let name = name.into();
        let unit = unit.into();
        if name.is_empty() {
            return Err(GraphParameterError::EmptyName);
        }
        if !minimum.is_finite() || !maximum.is_finite() || minimum > maximum {
            return Err(GraphParameterError::InvalidRange { minimum, maximum });
        }
        if pass.graph_id != self.graph_id {
            return Err(GraphParameterError::ForeignGraphParameterPass { pass });
        }
        let Some(Pass::Compute(compute)) = self.passes.get(pass.index as usize) else {
            return Err(GraphParameterError::InvalidPass { pass });
        };
        if !byte_offset.is_multiple_of(std::mem::size_of::<f32>()) {
            return Err(GraphParameterError::MisalignedSlot { byte_offset });
        }
        let end = byte_offset.checked_add(std::mem::size_of::<f32>()).ok_or(
            GraphParameterError::SlotOutOfBounds {
                pass,
                byte_offset,
                parameter_bytes: compute.parameters.len(),
            },
        )?;
        if end > compute.parameters.len() {
            return Err(GraphParameterError::SlotOutOfBounds {
                pass,
                byte_offset,
                parameter_bytes: compute.parameters.len(),
            });
        }
        let id = GraphParameterId {
            graph_id: self.graph_id,
            index: u32::try_from(self.parameter_slots.len())
                .expect("graph parameter identity space exhausted"),
        };
        if let Some(existing) = self.parameter_slots.iter().find(|slot| {
            slot.pass == pass
                && byte_offset < slot.byte_offset + std::mem::size_of::<f32>()
                && slot.byte_offset < end
        }) {
            return Err(GraphParameterError::OverlappingSlots {
                pass,
                first: existing.id,
                second: id,
            });
        }
        let default = f32::from_ne_bytes(
            compute.parameters[byte_offset..end]
                .try_into()
                .expect("validated four-byte parameter range"),
        );
        if !default.is_finite() {
            return Err(GraphParameterError::NonFiniteDefault { pass, byte_offset });
        }
        if !(minimum..=maximum).contains(&default) {
            return Err(GraphParameterError::DefaultOutOfRange {
                pass,
                byte_offset,
                value: default,
                minimum,
                maximum,
            });
        }
        self.parameter_slots.push(GraphParameterSlot {
            id,
            name,
            pass,
            byte_offset,
            value_type: GraphParameterType::F32,
            unit,
            minimum_bits: minimum.to_bits(),
            maximum_bits: maximum.to_bits(),
        });
        Ok(id)
    }

    /// Returns parameter declarations that contribute to the selected output texture.
    ///
    /// Results retain graph declaration order. IDs are graph-local and must be rebound after
    /// rebuilding or loading a graph document.
    pub fn parameters_for_output(&self, output: TextureId) -> Vec<GraphParameterDescriptor> {
        if !self.has_texture(output) {
            return Vec::new();
        }
        let mut live_textures = HashSet::from([output]);
        let mut reachable_passes = HashSet::new();
        for (index, pass) in self.passes.iter().enumerate().rev() {
            let writes_live_texture = match pass {
                Pass::Upload { texture, .. } => live_textures.contains(texture),
                Pass::CopyTexture { destination, .. } => live_textures.contains(destination),
                Pass::Compute(compute) => compute
                    .writes
                    .iter()
                    .any(|texture| live_textures.contains(texture)),
                Pass::MixedCompute(compute) => compute
                    .writes
                    .iter()
                    .any(|texture| live_textures.contains(texture)),
                Pass::BufferUpload { .. }
                | Pass::BufferCompute(_)
                | Pass::IndirectBufferCompute(_)
                | Pass::ExternalInference(_) => false,
            };
            if !writes_live_texture {
                continue;
            }
            let pass_id = PassId {
                graph_id: self.graph_id,
                index: index as u32,
            };
            reachable_passes.insert(pass_id);
            match pass {
                Pass::CopyTexture {
                    source,
                    destination,
                } => {
                    live_textures.remove(destination);
                    live_textures.insert(*source);
                }
                Pass::Compute(compute) => {
                    for texture in &compute.writes {
                        live_textures.remove(texture);
                    }
                    live_textures.extend(compute.reads.iter().copied());
                }
                Pass::MixedCompute(compute) => {
                    for texture in &compute.writes {
                        live_textures.remove(texture);
                    }
                    live_textures.extend(compute.reads.iter().copied());
                }
                Pass::Upload { texture, .. } => {
                    live_textures.remove(texture);
                }
                Pass::BufferUpload { .. }
                | Pass::BufferCompute(_)
                | Pass::IndirectBufferCompute(_)
                | Pass::ExternalInference(_) => {}
            }
        }
        self.parameter_slots
            .iter()
            .filter(|slot| reachable_passes.contains(&slot.pass))
            .cloned()
            .collect()
    }

    /// Validates and attaches a configured graph operation.
    ///
    /// The operation is still represented by the graph's neutral intermediate form. Backend
    /// dispatch, pass fusion, resource lifetime analysis, and execution happen after
    /// [`Self::finish`] compiles the complete graph. A failed attachment rolls back newly appended
    /// graph state without copying resources already declared by earlier nodes.
    pub fn attach<N: GraphNode>(&mut self, node: N) -> Result<N::Output, N::Error> {
        let checkpoint = GraphCheckpoint::capture(self);
        match node.attach(self) {
            Ok(output) => Ok(output),
            Err(error) => {
                checkpoint.restore(self);
                Err(error)
            }
        }
    }

    fn ensure_graph_id(&mut self) -> u64 {
        if self.graph_id == 0 {
            let graph_id = NEXT_GRAPH_ID.fetch_add(1, Ordering::Relaxed);
            assert_ne!(graph_id, 0, "render graph identity space exhausted");
            self.graph_id = graph_id;
        }
        self.graph_id
    }

    fn next_pass_id(&mut self) -> PassId {
        PassId {
            graph_id: self.ensure_graph_id(),
            index: self.passes.len() as u32,
        }
    }

    fn next_step_id(&mut self) -> StepId {
        StepId {
            graph_id: self.ensure_graph_id(),
            index: self.steps.len() as u32,
        }
    }

    fn push_pass(&mut self, pass: Pass) -> PassId {
        let pass_id = self.next_pass_id();
        let step_id = self.next_step_id();
        self.passes.push(pass.clone());
        self.steps.push(PlanStep::Pass {
            id: step_id,
            pass_id,
            pass,
        });
        pass_id
    }

    /// Declares a transient logical texture.
    pub fn create_texture(&mut self, desc: TextureDesc) -> Result<TextureId, GraphError> {
        desc.validate().map_err(GraphError::InvalidDescriptor)?;
        let id = TextureId {
            graph_id: self.ensure_graph_id(),
            index: self.textures.len() as u32,
        };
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
        let id = TextureId {
            graph_id: self.ensure_graph_id(),
            index: self.textures.len() as u32,
        };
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
        let id = TextureId {
            graph_id: self.ensure_graph_id(),
            index: self.textures.len() as u32,
        };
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
        let id = TextureId {
            graph_id: self.ensure_graph_id(),
            index: self.textures.len() as u32,
        };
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
        let id = TextureId {
            graph_id: self.ensure_graph_id(),
            index: self.textures.len() as u32,
        };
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
        let id = BufferId {
            graph_id: self.ensure_graph_id(),
            index: self.buffers.len() as u32,
        };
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
        let id = BufferId {
            graph_id: self.ensure_graph_id(),
            index: self.buffers.len() as u32,
        };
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
        let id = TensorId {
            graph_id: self.ensure_graph_id(),
            index: self.tensors.len() as u32,
        };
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
        let id = TensorId {
            graph_id: self.ensure_graph_id(),
            index: self.tensors.len() as u32,
        };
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

    /// Records an explicit host-staged image/tensor conversion in the graph.
    ///
    /// The conversion is deliberately not lowered to a backend compute pass. A concrete session
    /// owns the readback/upload operations and must report their completion separately.
    pub fn add_tensor_conversion_pass(
        &mut self,
        pass: TensorConversionPass,
    ) -> Result<(), GraphError> {
        if pass.label.is_empty() {
            return Err(GraphError::EmptyTensorConversionLabel);
        }
        if !self.has_texture(pass.texture) {
            return Err(GraphError::UnknownTexture {
                texture: pass.texture,
            });
        }
        if !self.has_tensor(pass.tensor) {
            return Err(GraphError::UnknownTensor {
                tensor: pass.tensor,
            });
        }
        let texture_desc = self
            .texture_desc(pass.texture)
            .expect("conversion texture was checked above");
        let tensor_desc = self
            .tensor_descriptor(pass.tensor)
            .expect("conversion tensor was checked above");
        validate_tensor_conversion_contract(&pass, texture_desc, tensor_desc)
            .map_err(GraphError::InvalidTensorConversion)?;
        let id = self.next_step_id();
        self.steps.push(PlanStep::TensorConversion {
            id,
            conversion: pass.clone(),
        });
        self.tensor_conversions.push(pass);
        Ok(())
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
            return Err(GraphError::ZeroCopy(ZeroCopyError::CapabilityMissing {
                provider: requested_zero_copy_provider(&request),
                reason: "the graph has no shared external tensor resource".into(),
            }));
        }
        Err(GraphError::ZeroCopy(ZeroCopyError::CapabilityMissing {
            provider: requested_zero_copy_provider(&request),
            reason: "physical provider capabilities were not supplied to the neutral graph".into(),
        }))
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

        Ok(self.push_pass(Pass::ExternalInference(pass)))
    }

    /// Returns the descriptor of a declared logical buffer.
    pub fn buffer_desc(&self, buffer: BufferId) -> Option<BufferDesc> {
        self.buffers
            .get(buffer.index() as usize)
            .filter(|resource| resource.id == buffer)
            .map(|resource| resource.desc)
    }

    /// Returns the descriptor of a declared logical texture.
    pub fn texture_desc(&self, texture: TextureId) -> Option<TextureDesc> {
        self.textures
            .get(texture.index() as usize)
            .filter(|resource| resource.id == texture)
            .map(|resource| resource.desc)
    }

    /// Returns semantic image metadata for a resource when it was declared with `create_image`
    /// or `import_image`.
    pub fn image_desc(&self, texture: TextureId) -> Option<&ImageDesc> {
        self.textures
            .get(texture.index() as usize)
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

        Ok(self.push_pass(Pass::Compute(pass)))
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
        let has_undeclared_readwrite_alias = pass.reads.iter().any(|buffer| {
            pass.writes.contains(buffer) && !has_single_readwrite_binding(&pass.bindings, *buffer)
        });
        if has_undeclared_readwrite_alias {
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

        Ok(self.push_pass(Pass::BufferCompute(pass)))
    }

    /// Adds a storage-buffer pass dispatched from a validated GPU-generated argument record.
    pub fn add_indirect_buffer_compute_pass(
        &mut self,
        pass: IndirectBufferComputePass,
    ) -> Result<PassId, GraphError> {
        for buffer in pass.reads.iter().chain(pass.writes.iter()) {
            if !self.has_buffer(*buffer) {
                return Err(GraphError::UnknownBuffer { buffer: *buffer });
            }
        }
        let has_undeclared_readwrite_alias = pass.reads.iter().any(|buffer| {
            pass.writes.contains(buffer) && !has_single_readwrite_binding(&pass.bindings, *buffer)
        });
        if has_undeclared_readwrite_alias || pass.writes.contains(&pass.dispatch.buffer) {
            return Err(GraphError::ReadWriteBufferAlias { label: pass.label });
        }

        let dispatch_resource =
            self.buffer_resource(pass.dispatch.buffer)
                .ok_or(GraphError::UnknownBuffer {
                    buffer: pass.dispatch.buffer,
                })?;
        if !dispatch_resource.desc.usage.contains(BufferUsage::INDIRECT) {
            return Err(GraphError::MissingBufferUsage {
                buffer: pass.dispatch.buffer,
                required: BufferUsage::INDIRECT,
            });
        }
        if !pass.dispatch.offset.is_multiple_of(4) {
            return Err(GraphError::MisalignedIndirectDispatch {
                label: pass.label,
                offset: pass.dispatch.offset,
            });
        }
        if pass
            .dispatch
            .offset
            .checked_add(12)
            .is_none_or(|end| end > dispatch_resource.desc.size)
        {
            return Err(GraphError::IndirectDispatchOutOfRange {
                label: pass.label,
                buffer: pass.dispatch.buffer,
                offset: pass.dispatch.offset,
                size: dispatch_resource.desc.size,
            });
        }

        let mut slots = HashSet::new();
        for binding in &pass.bindings {
            if binding.buffer == pass.dispatch.buffer && binding.access != Access::Read {
                return Err(GraphError::ReadWriteBufferAlias { label: pass.label });
            }
            if !slots.insert(binding.slot) {
                return Err(GraphError::DuplicateBindingSlot {
                    label: pass.label,
                    slot: binding.slot,
                });
            }
            let resource =
                self.buffer_resource(binding.buffer)
                    .ok_or(GraphError::UnknownBuffer {
                        buffer: binding.buffer,
                    })?;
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

        Ok(self.push_pass(Pass::IndirectBufferCompute(pass)))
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
        Ok(self.push_pass(Pass::MixedCompute(pass)))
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

    /// Registers WGSL together with the semantic contract required for pointwise fusion.
    ///
    /// The source is retained for ordinary backend execution. Fusion never parses or
    /// concatenates it; it uses only the typed [`PointwiseSemantics`] record and generates a
    /// shader from the supported semantic operations.
    pub fn register_pointwise_wgsl(
        &mut self,
        shader: ShaderId,
        source: impl Into<String>,
        semantics: PointwiseSemantics,
    ) -> Result<(), GraphError> {
        self.register_wgsl(shader.clone(), source)?;
        if let Some((_, existing)) = self
            .pointwise_semantics
            .iter()
            .find(|(registered, _)| registered == &shader)
        {
            if existing != &semantics {
                return Err(GraphError::PointwiseSemanticsConflict { shader });
            }
            return Ok(());
        }
        self.pointwise_semantics.push((shader, semantics));
        Ok(())
    }

    /// Adds an explicit tightly packed upload operation for an RGBA8 texture.
    pub fn add_upload(&mut self, texture: TextureId, data: Vec<u8>) -> Result<PassId, GraphError> {
        let resource = self
            .textures
            .get(texture.index() as usize)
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

        Ok(self.push_pass(Pass::Upload { texture, data }))
    }

    /// Adds a native texture copy between compatible resources.
    pub fn add_texture_copy(
        &mut self,
        source: TextureId,
        destination: TextureId,
    ) -> Result<PassId, GraphError> {
        let source_desc = self
            .texture_desc(source)
            .ok_or(GraphError::UnknownTexture { texture: source })?;
        let destination_desc =
            self.texture_desc(destination)
                .ok_or(GraphError::UnknownTexture {
                    texture: destination,
                })?;
        if !source_desc.usage.contains(TextureUsage::COPY_SRC) {
            return Err(GraphError::MissingTextureUsage {
                texture: source,
                required: TextureUsage::COPY_SRC,
            });
        }
        if !destination_desc.usage.contains(TextureUsage::COPY_DST) {
            return Err(GraphError::MissingTextureUsage {
                texture: destination,
                required: TextureUsage::COPY_DST,
            });
        }
        if source == destination {
            return Err(GraphError::ReadWriteAlias {
                label: "texture.copy".to_owned(),
            });
        }
        if source_desc.dimension != ResourceDimension::D2
            || destination_desc.dimension != ResourceDimension::D2
            || source_desc.extent != destination_desc.extent
            || source_desc.format != destination_desc.format
            || source_desc.mip_levels != destination_desc.mip_levels
            || source_desc.array_layers != destination_desc.array_layers
            || source_desc.mip_levels != 1
            || source_desc.array_layers != 1
        {
            return Err(GraphError::TextureCopyDescriptorMismatch {
                source,
                destination,
            });
        }
        Ok(self.push_pass(Pass::CopyTexture {
            source,
            destination,
        }))
    }

    /// Returns the number of graph upload passes currently targeting `texture`.
    #[doc(hidden)]
    pub fn upload_count(&self, texture: TextureId) -> usize {
        self.passes
            .iter()
            .filter(
                |pass| matches!(pass, Pass::Upload { texture: target, .. } if *target == texture),
            )
            .count()
    }

    /// Adds a tightly packed upload operation for a logical buffer.
    pub fn add_buffer_upload(
        &mut self,
        buffer: BufferId,
        data: Vec<u8>,
    ) -> Result<PassId, GraphError> {
        let resource = self
            .buffers
            .get(buffer.index() as usize)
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
        Ok(self.push_pass(Pass::BufferUpload { buffer, data }))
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
                Pass::CopyTexture { destination, .. } => {
                    writers.entry(*destination).or_default().push(index);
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
                Pass::IndirectBufferCompute(compute) => {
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

        let conversion_tensor_outputs = self
            .tensor_conversions
            .iter()
            .filter_map(|conversion| {
                (conversion.kind == TensorConversionKind::ImageToTensor)
                    .then_some(conversion.tensor)
            })
            .collect::<HashSet<_>>();
        let conversion_texture_outputs = self
            .tensor_conversions
            .iter()
            .filter_map(|conversion| {
                (conversion.kind == TensorConversionKind::TensorToImage)
                    .then_some(conversion.texture)
            })
            .collect::<HashSet<_>>();
        for conversion in &self.tensor_conversions {
            if !self.has_texture(conversion.texture) {
                return Err(GraphError::UnknownTexture {
                    texture: conversion.texture,
                });
            }
            if !self.has_tensor(conversion.tensor) {
                return Err(GraphError::UnknownTensor {
                    tensor: conversion.tensor,
                });
            }
            match conversion.kind {
                TensorConversionKind::ImageToTensor => {
                    let imported = self
                        .textures
                        .get(conversion.texture.index() as usize)
                        .is_some_and(|resource| resource.external);
                    if !imported
                        && !writers.contains_key(&conversion.texture)
                        && !conversion_texture_outputs.contains(&conversion.texture)
                    {
                        return Err(GraphError::ReadBeforeWrite {
                            texture: conversion.texture,
                        });
                    }
                }
                TensorConversionKind::TensorToImage => {
                    let imported = self
                        .tensors
                        .get(conversion.tensor.index() as usize)
                        .is_some_and(|resource| resource.external);
                    if !imported
                        && !tensor_writers.contains_key(&conversion.tensor)
                        && !conversion_tensor_outputs.contains(&conversion.tensor)
                    {
                        return Err(GraphError::ReadBeforeWriteTensor {
                            tensor: conversion.tensor,
                        });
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
                    .get(texture.index() as usize)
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
                    .get(buffer.index() as usize)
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
                    .get(tensor.index() as usize)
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
                            .get(texture.index() as usize)
                            .is_some_and(|resource| resource.external);
                        if !imported
                            && !writers.contains_key(texture)
                            && !conversion_texture_outputs.contains(texture)
                        {
                            return Err(GraphError::ReadBeforeWrite { texture: *texture });
                        }
                    }
                }
                Pass::MixedCompute(compute) => {
                    for texture in &compute.reads {
                        let imported = self
                            .textures
                            .get(texture.index() as usize)
                            .is_some_and(|resource| resource.external);
                        if !imported
                            && !writers.contains_key(texture)
                            && !conversion_texture_outputs.contains(texture)
                        {
                            return Err(GraphError::ReadBeforeWrite { texture: *texture });
                        }
                    }
                    for buffer in &compute.buffer_reads {
                        let imported = self
                            .buffers
                            .get(buffer.index() as usize)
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
                            .get(buffer.index() as usize)
                            .is_some_and(|resource| resource.external);
                        if !imported && !buffer_writers.contains_key(buffer) {
                            return Err(GraphError::ReadBeforeWriteBuffer { buffer: *buffer });
                        }
                    }
                }
                Pass::IndirectBufferCompute(compute) => {
                    for buffer in compute
                        .reads
                        .iter()
                        .copied()
                        .chain(std::iter::once(compute.dispatch.buffer))
                    {
                        let imported = self
                            .buffers
                            .get(buffer.index() as usize)
                            .is_some_and(|resource| resource.external);
                        if !imported && !buffer_writers.contains_key(&buffer) {
                            return Err(GraphError::ReadBeforeWriteBuffer { buffer });
                        }
                    }
                }
                Pass::ExternalInference(inference) => {
                    for binding in &inference.inputs {
                        let imported = self
                            .tensors
                            .get(binding.tensor.index() as usize)
                            .is_some_and(|resource| resource.external);
                        if !imported
                            && !tensor_writers.contains_key(&binding.tensor)
                            && !conversion_tensor_outputs.contains(&binding.tensor)
                        {
                            return Err(GraphError::ReadBeforeWriteTensor {
                                tensor: binding.tensor,
                            });
                        }
                    }
                }
                Pass::CopyTexture { source, .. } => {
                    let imported = self
                        .textures
                        .get(source.index() as usize)
                        .is_some_and(|resource| resource.external);
                    if !imported && !writers.contains_key(source) {
                        return Err(GraphError::ReadBeforeWrite { texture: *source });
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
        let mut pass_step_indices = vec![usize::MAX; self.passes.len()];
        for (step_index, step) in self.steps.iter().enumerate() {
            if let PlanStep::Pass { pass_id, .. } = step {
                pass_step_indices[pass_id.index as usize] = step_index;
            }
        }

        let mut step_edges = vec![HashSet::<usize>::new(); self.steps.len()];
        for (from_pass, outgoing) in edges.iter().enumerate() {
            for &to_pass in outgoing {
                step_edges[pass_step_indices[from_pass]].insert(pass_step_indices[to_pass]);
            }
        }
        for (left_index, pair) in self.steps.windows(2).enumerate() {
            let left_is_conversion = matches!(pair[0], PlanStep::TensorConversion { .. });
            let right_is_conversion = matches!(pair[1], PlanStep::TensorConversion { .. });
            if left_is_conversion || right_is_conversion {
                step_edges[left_index].insert(left_index + 1);
            }
        }

        let mut step_indegree = vec![0_usize; self.steps.len()];
        for outgoing in &step_edges {
            for &target in outgoing {
                step_indegree[target] += 1;
            }
        }
        let mut ready = (0..self.steps.len())
            .filter(|index| step_indegree[*index] == 0)
            .collect::<BTreeSet<_>>();
        let mut step_order = Vec::with_capacity(self.steps.len());
        while let Some(index) = ready.pop_first() {
            step_order.push(index);
            for &target in &step_edges[index] {
                step_indegree[target] -= 1;
                if step_indegree[target] == 0 {
                    ready.insert(target);
                }
            }
        }
        if step_order.len() != self.steps.len() {
            return Err(GraphError::DependencyCycle);
        }

        let steps = step_order
            .iter()
            .map(|index| self.steps[*index].clone())
            .collect::<Vec<_>>();
        let pass_ids = steps
            .iter()
            .filter_map(|step| match step {
                PlanStep::Pass { pass_id, .. } => Some(*pass_id),
                PlanStep::TensorConversion { .. } => None,
            })
            .collect();
        let passes = steps
            .iter()
            .filter_map(|step| match step {
                PlanStep::Pass { pass, .. } => Some(pass.clone()),
                PlanStep::TensorConversion { .. } => None,
            })
            .collect();

        Ok(RenderPlan {
            graph_id: self.graph_id,
            textures: self.textures,
            buffers: self.buffers,
            tensors: self.tensors,
            passes,
            pass_ids,
            parameter_slots: self.parameter_slots,
            steps,
            tensor_conversions: self.tensor_conversions,
            shader_sources: self.shader_sources,
            pointwise_semantics: self.pointwise_semantics,
            fused_operations: Vec::new(),
            selected_textures: Vec::new(),
            history_textures: self.history_textures,
            runtime_repeat_regions: self.runtime_repeat_regions,
        })
    }

    fn has_texture(&self, id: TextureId) -> bool {
        self.textures
            .get(id.index() as usize)
            .is_some_and(|resource| resource.id == id)
    }

    fn has_buffer(&self, id: BufferId) -> bool {
        self.buffers
            .get(id.index() as usize)
            .is_some_and(|resource| resource.id == id)
    }

    fn has_tensor(&self, id: TensorId) -> bool {
        self.tensors
            .get(id.index() as usize)
            .is_some_and(|resource| resource.id == id)
    }

    fn texture_resource(&self, id: TextureId) -> Option<&TextureResource> {
        self.textures
            .get(id.index() as usize)
            .filter(|resource| resource.id == id)
    }

    fn buffer_resource(&self, id: BufferId) -> Option<&BufferResource> {
        self.buffers
            .get(id.index() as usize)
            .filter(|resource| resource.id == id)
    }

    fn tensor_resource(&self, id: TensorId) -> Option<&TensorResource> {
        self.tensors
            .get(id.index() as usize)
            .filter(|resource| resource.id == id)
    }
}

fn pass_reads(pass: &Pass, texture: TextureId) -> bool {
    match pass {
        Pass::CopyTexture { source, .. } => *source == texture,
        Pass::Upload { .. }
        | Pass::BufferUpload { .. }
        | Pass::BufferCompute(_)
        | Pass::IndirectBufferCompute(_)
        | Pass::ExternalInference(_) => false,
        Pass::Compute(compute) => compute.reads.contains(&texture),
        Pass::MixedCompute(compute) => compute.reads.contains(&texture),
    }
}

fn pass_textures(pass: &Pass) -> impl Iterator<Item = TextureId> + '_ {
    match pass {
        Pass::Upload { texture, .. } => EitherTextureIter::One(std::iter::once(*texture)),
        Pass::CopyTexture {
            source,
            destination,
        } => EitherTextureIter::Pair([*source, *destination].into_iter()),
        Pass::Compute(compute) => {
            EitherTextureIter::Many(compute.reads.iter().chain(compute.writes.iter()).copied())
        }
        Pass::MixedCompute(compute) => {
            EitherTextureIter::Many(compute.reads.iter().chain(compute.writes.iter()).copied())
        }
        Pass::BufferUpload { .. }
        | Pass::BufferCompute(_)
        | Pass::IndirectBufferCompute(_)
        | Pass::ExternalInference(_) => EitherTextureIter::Empty,
    }
}

fn pass_buffers(pass: &Pass) -> Vec<BufferId> {
    match pass {
        Pass::BufferUpload { buffer, .. } => vec![*buffer],
        Pass::MixedCompute(compute) => compute
            .buffer_reads
            .iter()
            .chain(&compute.buffer_writes)
            .chain(
                compute
                    .buffer_bindings
                    .iter()
                    .map(|binding| &binding.buffer),
            )
            .copied()
            .collect(),
        Pass::BufferCompute(compute) => compute
            .reads
            .iter()
            .chain(&compute.writes)
            .chain(compute.bindings.iter().map(|binding| &binding.buffer))
            .copied()
            .collect(),
        Pass::IndirectBufferCompute(compute) => compute
            .reads
            .iter()
            .chain(&compute.writes)
            .chain(compute.bindings.iter().map(|binding| &binding.buffer))
            .copied()
            .chain(std::iter::once(compute.dispatch.buffer))
            .collect(),
        Pass::Upload { .. }
        | Pass::CopyTexture { .. }
        | Pass::Compute(_)
        | Pass::ExternalInference(_) => Vec::new(),
    }
}

enum EitherTextureIter<A, B> {
    Empty,
    One(A),
    Pair(std::array::IntoIter<TextureId, 2>),
    Many(B),
}

impl<A, B> Iterator for EitherTextureIter<A, B>
where
    A: Iterator<Item = TextureId>,
    B: Iterator<Item = TextureId>,
{
    type Item = TextureId;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Empty => None,
            Self::One(iterator) => iterator.next(),
            Self::Pair(iterator) => iterator.next(),
            Self::Many(iterator) => iterator.next(),
        }
    }
}

fn pass_reads_buffer(pass: &Pass, buffer: BufferId) -> bool {
    match pass {
        Pass::BufferCompute(compute) => compute.reads.contains(&buffer),
        Pass::IndirectBufferCompute(compute) => {
            compute.reads.contains(&buffer) || compute.dispatch.buffer == buffer
        }
        Pass::MixedCompute(compute) => compute.buffer_reads.contains(&buffer),
        Pass::Upload { .. }
        | Pass::BufferUpload { .. }
        | Pass::CopyTexture { .. }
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
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphError {
    /// A resource descriptor is invalid.
    InvalidDescriptor(DescriptorError),
    /// A tensor descriptor is outside the implemented neutral graph contract.
    InvalidTensorDescriptor(TensorDescriptorError),
    /// The graph cannot prove a physical external-memory contract without a provider adapter.
    ZeroCopy(ZeroCopyError),
    /// A pass references a resource that is not declared in this graph.
    UnknownTexture {
        /// Identifier of the affected texture.
        texture: TextureId,
    },
    /// A pass references a buffer that is not declared in this graph.
    UnknownBuffer {
        /// Identifier of the affected buffer.
        buffer: BufferId,
    },
    /// A pass references a tensor that is not declared in this graph.
    UnknownTensor {
        /// Identifier of the affected tensor.
        tensor: TensorId,
    },
    /// A tensor resource needs a non-empty diagnostic label.
    EmptyTensorLabel,
    /// A conversion pass needs a non-empty diagnostic label.
    EmptyTensorConversionLabel,
    /// A conversion pass must use the copy direction declared by its kind.
    InvalidTensorConversionPlacement {
        /// Label associated with the affected operation or pass.
        label: String,
    },
    /// A conversion pass does not satisfy the executable image/tensor contract.
    InvalidTensorConversion(TensorConversionExecutionError),
    /// An external inference pass needs a non-empty diagnostic label.
    EmptyExternalPassLabel,
    /// An external inference pass has no stable operation or runtime ABI identity.
    InvalidExternalOperation {
        /// Label associated with the affected operation or pass.
        label: String,
    },
    /// An external inference pass must bind at least one input tensor.
    MissingExternalInputs {
        /// Label associated with the affected operation or pass.
        label: String,
    },
    /// An external inference pass must bind at least one output tensor.
    MissingExternalOutputs {
        /// Label associated with the affected operation or pass.
        label: String,
    },
    /// A preferred provider policy has no candidates.
    EmptyPreferredProviders {
        /// Label associated with the affected operation or pass.
        label: String,
    },
    /// An external inference binding name is empty.
    EmptyExternalBindingName {
        /// Label associated with the affected operation or pass.
        label: String,
    },
    /// Two external input/output bindings use the same name.
    DuplicateExternalBindingName {
        /// Label associated with the affected operation or pass.
        label: String,
        /// Name associated with the binding or plane.
        name: String,
    },
    /// An external operation binding does not match its graph tensor descriptor.
    ExternalTensorDescriptorMismatch {
        /// Label associated with the affected operation or pass.
        label: String,
        /// Identifier of the affected tensor.
        tensor: TensorId,
    },
    /// A tensor is bound more than once by an external pass.
    ExternalTensorAlias {
        /// Label associated with the affected operation or pass.
        label: String,
        /// Identifier of the affected tensor.
        tensor: TensorId,
    },
    /// A compute pass has a zero workgroup dimension.
    ZeroDispatch {
        /// Label associated with the affected operation or pass.
        label: String,
    },
    /// The byte offset of an indirect dispatch record is not four-byte aligned.
    MisalignedIndirectDispatch {
        /// Label associated with the affected operation or pass.
        label: String,
        /// Byte offset of the indirect dispatch record.
        offset: u64,
    },
    /// The 12-byte indirect dispatch record is outside its buffer declaration.
    IndirectDispatchOutOfRange {
        /// Label associated with the affected operation or pass.
        label: String,
        /// Identifier of the affected buffer.
        buffer: BufferId,
        /// Byte offset of the indirect dispatch record.
        offset: u64,
        /// Size of the declared indirect-dispatch buffer in bytes.
        size: u64,
    },
    /// A mixed pass supports at most one input and one output texture.
    MixedTextureArity {
        /// Label associated with the affected operation or pass.
        label: String,
    },
    /// Mixed storage bindings must start at slot 2 and remain contiguous.
    NonSequentialBindingSlot {
        /// Label associated with the affected operation or pass.
        label: String,
    },
    /// A pass declares a resource as both read and write.
    ReadWriteAlias {
        /// Label associated with the affected operation or pass.
        label: String,
    },
    /// A pass reads a resource before any pass writes it.
    ReadBeforeWrite {
        /// Identifier of the affected texture.
        texture: TextureId,
    },
    /// A pass reads a buffer before any pass writes it.
    ReadBeforeWriteBuffer {
        /// Identifier of the affected buffer.
        buffer: BufferId,
    },
    /// An external operation reads a tensor before any operation writes it.
    ReadBeforeWriteTensor {
        /// Identifier of the affected tensor.
        tensor: TensorId,
    },
    /// A buffer pass declares the same buffer as read and write.
    ReadWriteBufferAlias {
        /// Label associated with the affected operation or pass.
        label: String,
    },
    /// A storage buffer does not declare the required usage.
    MissingBufferUsage {
        /// Identifier of the affected buffer.
        buffer: BufferId,
        /// Resource usage required by the operation.
        required: BufferUsage,
    },
    /// A buffer binding range is outside its declaration.
    InvalidBufferRange(BufferRangeError),
    /// Two buffer bindings use the same shader slot.
    DuplicateBindingSlot {
        /// Label associated with the affected operation or pass.
        label: String,
        /// Shader binding slot.
        slot: u32,
    },
    /// A binding access mode is not represented in the pass read/write sets.
    BindingAccessMismatch {
        /// Label associated with the affected operation or pass.
        label: String,
        /// Identifier of the affected buffer.
        buffer: BufferId,
        /// Declared access mode for the buffer binding.
        access: Access,
    },
    /// A buffer upload exceeds the host address space.
    BufferUploadTooLarge {
        /// Identifier of the affected buffer.
        buffer: BufferId,
    },
    /// A buffer upload has a different length than its declaration.
    BufferUploadLength {
        /// Identifier of the affected buffer.
        buffer: BufferId,
        /// Required buffer upload byte length.
        expected: usize,
        /// Provided buffer upload byte length.
        actual: usize,
    },
    /// A persistent history resource is read-only inside a graph.
    HistoryWrite {
        /// Identifier of the affected texture.
        texture: TextureId,
    },
    /// A graph operation requires a texture format that the resource does not provide.
    UnsupportedTextureFormat {
        /// Identifier of the affected texture.
        texture: TextureId,
    },
    /// An upload size cannot be represented by the host allocation type.
    UploadTooLarge {
        /// Identifier of the affected texture.
        texture: TextureId,
    },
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
    /// Two textures do not have compatible descriptors for a native copy pass.
    TextureCopyDescriptorMismatch {
        /// Copy source resource.
        source: TextureId,
        /// Copy destination resource.
        destination: TextureId,
    },
    /// A runtime repeat region has invalid pass identities, bounds, or status range.
    InvalidRuntimeRepeatRegion,
    /// A logical shader ID was registered with two different sources.
    ShaderSourceConflict {
        /// Logical shader identifier.
        shader: ShaderId,
    },
    /// A logical shader ID was registered with conflicting pointwise semantics.
    PointwiseSemanticsConflict {
        /// Logical shader identifier.
        shader: ShaderId,
    },
    /// A validated plan does not contain an upload for the requested texture.
    MissingUpload {
        /// Identifier of the affected texture.
        texture: TextureId,
    },
    /// No logical output was supplied to the multi-output optimizer.
    EmptyOutputSelection,
    /// A transient buffer output has no upload or compute pass producing its contents.
    BufferOutputNotProduced {
        /// Identifier of the affected buffer.
        buffer: BufferId,
    },
    /// An external output refers to a pass outside this plan.
    UnknownExternalPass {
        /// Identifier of the affected pass.
        pass: PassId,
    },
    /// An external output name/tensor pair is not declared by its pass.
    ExternalOutputNotFound {
        /// Identifier of the affected pass.
        pass: PassId,
        /// Name associated with the binding or plane.
        name: String,
        /// Identifier of the affected tensor.
        tensor: TensorId,
    },
    /// A transient output has no upload or compute pass producing its contents.
    OutputNotProduced {
        /// Identifier of the affected texture.
        texture: TextureId,
    },
    /// A transient tensor output has no external operation producing its contents.
    TensorOutputNotProduced {
        /// Identifier of the affected tensor.
        tensor: TensorId,
    },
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
            Self::EmptyTensorConversionLabel => {
                formatter.write_str("tensor conversion label must not be empty")
            }
            Self::InvalidRuntimeRepeatRegion => {
                formatter.write_str("runtime repeat region has an invalid contract")
            }
            Self::InvalidTensorConversionPlacement { label } => write!(
                formatter,
                "tensor conversion {label:?} has an invalid staging copy placement"
            ),
            Self::InvalidTensorConversion(error) => {
                write!(formatter, "invalid tensor conversion: {error}")
            }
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
            Self::MisalignedIndirectDispatch { label, offset } => write!(
                formatter,
                "pass {label:?} has an unaligned indirect dispatch offset {offset}"
            ),
            Self::IndirectDispatchOutOfRange {
                label,
                buffer,
                offset,
                size,
            } => write!(
                formatter,
                "pass {label:?} indirect dispatch {buffer:?} at {offset} exceeds {size} bytes"
            ),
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
            Self::TextureCopyDescriptorMismatch {
                source,
                destination,
            } => write!(
                formatter,
                "texture copy from {source:?} to {destination:?} requires matching 2D extent and format with one mip and one layer"
            ),
            Self::ShaderSourceConflict { shader } => {
                write!(
                    formatter,
                    "shader {shader:?} was registered with conflicting sources"
                )
            }
            Self::PointwiseSemanticsConflict { shader } => write!(
                formatter,
                "shader {shader:?} was registered with conflicting pointwise semantics"
            ),
            Self::MissingUpload { texture } => {
                write!(formatter, "plan has no upload for texture {texture:?}")
            }
            Self::EmptyOutputSelection => {
                formatter.write_str("at least one graph output is required")
            }
            Self::BufferOutputNotProduced { buffer } => {
                write!(
                    formatter,
                    "transient output buffer {buffer:?} is never produced"
                )
            }
            Self::UnknownExternalPass { pass } => {
                write!(formatter, "unknown external output pass {pass:?}")
            }
            Self::ExternalOutputNotFound { pass, name, tensor } => write!(
                formatter,
                "external output {name:?} for pass {pass:?} does not select tensor {tensor:?}"
            ),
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

impl Error for GraphError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::InvalidDescriptor(error) => Some(error),
            Self::InvalidTensorDescriptor(error) => Some(error),
            Self::InvalidTensorConversion(error) => Some(error),
            Self::ZeroCopy(error) => Some(error),
            Self::InvalidBufferRange(error) => Some(error),
            _ => None,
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
/// The segmented executor calls this trait only after a GPU segment has completed and before the
/// next segment is submitted. Implementations must not submit work independently; the encoder
/// supplied to [`Self::write_tensor`] belongs to the executor's next GPU segment.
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

        for (index, step) in plan.steps().iter().enumerate() {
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
            dispatched_tiles: ReportValue::Available(tile_plan.dispatches.len()),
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

#[cfg(test)]
mod graph_parameter_contract_tests {
    use super::*;

    fn parameter_graph() -> (
        RenderGraph,
        TextureId,
        PassId,
        PassId,
        GraphParameterId,
        GraphParameterId,
    ) {
        let mut graph = RenderGraph::new();
        let sampled = TextureUsage::SAMPLED | TextureUsage::COPY_DST;
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(1, 1, sampled))
            .unwrap();
        let first_output = graph
            .create_texture(TextureDesc::rgba8_2d(
                1,
                1,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ))
            .unwrap();
        let second_output = graph
            .create_texture(TextureDesc::rgba8_2d(
                1,
                1,
                TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
            ))
            .unwrap();
        let first = graph
            .add_compute_pass(ComputePass {
                label: "first exposure".into(),
                shader: ShaderId::new("motionforge.exposure"),
                reads: vec![input],
                writes: vec![first_output],
                workgroups: [1, 1, 1],
                parameters: [0.0_f32, 0.0, 0.0, 0.0]
                    .into_iter()
                    .flat_map(f32::to_ne_bytes)
                    .collect(),
            })
            .unwrap();
        let first_parameter = graph
            .register_f32_parameter(first, "first.exposure.stops", 0, -32.0, 32.0, "stops")
            .unwrap();
        let second = graph
            .add_compute_pass(ComputePass {
                label: "second exposure".into(),
                shader: ShaderId::new("motionforge.exposure"),
                reads: vec![first_output],
                writes: vec![second_output],
                workgroups: [1, 1, 1],
                parameters: [0.0_f32, 0.0, 0.0, 0.0]
                    .into_iter()
                    .flat_map(f32::to_ne_bytes)
                    .collect(),
            })
            .unwrap();
        let second_parameter = graph
            .register_f32_parameter(second, "second.exposure.stops", 0, -32.0, 32.0, "stops")
            .unwrap();
        (
            graph,
            second_output,
            first,
            second,
            first_parameter,
            second_parameter,
        )
    }

    fn single_exposure_plan(declare_slot: bool) -> RenderPlan {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                1,
                1,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let output = graph
            .create_texture(TextureDesc::rgba8_2d(
                1,
                1,
                TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
            ))
            .unwrap();
        let pass = graph
            .add_compute_pass(ComputePass {
                label: "exposure".into(),
                shader: ShaderId::new("motionforge.exposure"),
                reads: vec![input],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: [0.0_f32, 0.0, 0.0, 0.0]
                    .into_iter()
                    .flat_map(f32::to_ne_bytes)
                    .collect(),
            })
            .unwrap();
        if declare_slot {
            graph
                .register_f32_parameter(pass, "exposure.stops", 0, -32.0, 32.0, "stops")
                .unwrap();
        }
        graph.finish().unwrap()
    }

    #[test]
    fn parameter_slots_validate_graph_identity_ranges_and_payload_layout() {
        let (graph, output, first, _, first_parameter, _) = parameter_graph();
        let reachable = graph.parameters_for_output(output);
        assert_eq!(reachable.len(), 2);
        assert_eq!(reachable[0].id, first_parameter);
        assert_eq!(reachable[0].minimum(), -32.0);

        let plan = graph.finish().unwrap();
        let valid = GraphParameterSnapshot::try_new(vec![GraphParameterUpdate::new(
            first_parameter,
            GraphParameterValue::F32(2.0),
        )])
        .unwrap();
        assert!(plan.validate_parameter_snapshot(&valid).is_ok());
        assert!(matches!(
            plan.validate_parameter_snapshot(
                &GraphParameterSnapshot::try_new(vec![GraphParameterUpdate::new(
                    first_parameter,
                    GraphParameterValue::F32(33.0),
                )])
                .unwrap()
            ),
            Err(GraphParameterError::OutOfRange { .. })
        ));
        assert!(matches!(
            plan.validate_parameter_snapshot(
                &GraphParameterSnapshot::try_new(vec![GraphParameterUpdate::new(
                    first_parameter,
                    GraphParameterValue::F32x2([1.0, 2.0]),
                )])
                .unwrap()
            ),
            Err(GraphParameterError::WrongValueType { .. })
        ));
        assert!(matches!(
            graph_parameter_snapshot_duplicate(first_parameter),
            Err(GraphParameterError::DuplicateUpdate { .. })
        ));

        let mut foreign = RenderGraph::new();
        let foreign_input = foreign
            .import_texture(TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED))
            .unwrap();
        let foreign_output = foreign
            .create_texture(TextureDesc::rgba8_2d(
                1,
                1,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ))
            .unwrap();
        let foreign_pass = foreign
            .add_compute_pass(ComputePass {
                label: "foreign".into(),
                shader: ShaderId::new("motionforge.exposure"),
                reads: vec![foreign_input],
                writes: vec![foreign_output],
                workgroups: [1, 1, 1],
                parameters: vec![0; 16],
            })
            .unwrap();
        assert!(matches!(
            foreign.register_f32_parameter(foreign_pass, "misaligned", 2, -1.0, 1.0, "stops"),
            Err(GraphParameterError::MisalignedSlot { .. })
        ));
        assert!(matches!(
            foreign.register_f32_parameter(foreign_pass, "outside", 16, -1.0, 1.0, "stops"),
            Err(GraphParameterError::SlotOutOfBounds { .. })
        ));
        assert!(matches!(
            foreign.register_f32_parameter(foreign_pass, "bad range", 0, f32::NAN, 1.0, "stops"),
            Err(GraphParameterError::InvalidRange { .. })
        ));
        let foreign_parameter = foreign
            .register_f32_parameter(foreign_pass, "overlap", 0, -1.0, 1.0, "stops")
            .unwrap();
        assert!(matches!(
            foreign.register_f32_parameter(foreign_pass, "overlap again", 0, -1.0, 1.0, "stops"),
            Err(GraphParameterError::OverlappingSlots { .. })
        ));
        assert_ne!(first.graph_id, foreign_pass.graph_id);
        assert!(matches!(
            plan.validate_parameter_snapshot(
                &GraphParameterSnapshot::try_new(vec![GraphParameterUpdate::new(
                    foreign_parameter,
                    GraphParameterValue::F32(0.0),
                )])
                .unwrap()
            ),
            Err(GraphParameterError::ForeignGraph { .. })
        ));
    }

    #[test]
    fn fused_parameter_slots_remap_offsets_without_mutating_base_payloads() {
        let (graph, _output, first, second, first_parameter, second_parameter) = parameter_graph();
        let mut plan = graph.finish().unwrap();
        let fusion = plan.fuse_pointwise();
        assert_eq!(fusion.fused_passes, 1);
        assert_eq!(plan.passes().len(), 1);
        assert_eq!(plan.parameter_slots().len(), 2);
        assert_eq!(plan.parameter_slots()[0].pass, first);
        assert_eq!(plan.parameter_slots()[1].pass, first);
        assert_eq!(plan.parameter_slots()[0].byte_offset, 0);
        assert_eq!(plan.parameter_slots()[1].byte_offset, 16);
        assert!(
            plan.parameter_slots()
                .iter()
                .any(|slot| slot.id == first_parameter)
        );
        assert!(
            plan.parameter_slots()
                .iter()
                .any(|slot| slot.id == second_parameter)
        );

        let original_parameters = match &plan.passes()[0] {
            Pass::Compute(compute) => compute.parameters.clone(),
            pass => panic!("expected fused compute pass, got {pass:?}"),
        };
        let snapshot = GraphParameterSnapshot::try_new(vec![
            GraphParameterUpdate::new(first_parameter, GraphParameterValue::F32(3.0)),
            GraphParameterUpdate::new(second_parameter, GraphParameterValue::F32(-2.0)),
        ])
        .unwrap();
        plan.validate_parameter_snapshot(&snapshot).unwrap();
        let patched = plan
            .resolve_parameter_bytes_for_pass(first, &snapshot)
            .unwrap()
            .unwrap();
        assert_eq!(f32::from_ne_bytes(patched[0..4].try_into().unwrap()), 3.0);
        assert_eq!(
            f32::from_ne_bytes(patched[16..20].try_into().unwrap()),
            -2.0
        );
        assert!(matches!(
            &plan.passes()[0],
            Pass::Compute(compute) if compute.parameters == original_parameters
        ));
        assert!(
            plan.resolve_parameter_bytes_for_pass(second, &snapshot)
                .is_err()
        );
    }

    #[test]
    fn whole_plan_cache_key_includes_parameter_schema_and_ignores_snapshot_values() {
        const DIMENSIONS: &[ResourceDimension] = &[ResourceDimension::D2];
        const FORMATS: &[PixelFormat] = &[PixelFormat::Rgba8];
        let capabilities = BackendCapabilities {
            dimensions: DIMENSIONS,
            formats: FORMATS,
            max_additional_sampled_resources: 0,
            supports_native_shaders: false,
        };
        let static_plan = single_exposure_plan(false);
        let dynamic_plan = single_exposure_plan(true);
        assert_ne!(
            static_plan.cache_key(capabilities),
            dynamic_plan.cache_key(capabilities),
            "declared slot schema must affect whole-plan identity"
        );

        let parameter = dynamic_plan.parameter_slots()[0].id;
        let first = GraphParameterSnapshot::try_new(vec![GraphParameterUpdate::new(
            parameter,
            GraphParameterValue::F32(-1.0),
        )])
        .unwrap();
        let second = GraphParameterSnapshot::try_new(vec![GraphParameterUpdate::new(
            parameter,
            GraphParameterValue::F32(1.0),
        )])
        .unwrap();
        dynamic_plan.validate_parameter_snapshot(&first).unwrap();
        dynamic_plan.validate_parameter_snapshot(&second).unwrap();
        assert_eq!(
            dynamic_plan.cache_key(capabilities),
            dynamic_plan.cache_key(capabilities),
            "per-frame snapshots must not mutate the immutable plan key"
        );
    }

    #[test]
    fn generated_multi_operation_fusion_declares_uniform_fields_with_wgsl_commas() {
        let source = generate_fused_wgsl(&[
            PointwiseOperation::Exposure,
            PointwiseOperation::Gamma,
            PointwiseOperation::Exposure,
        ]);
        assert!(
            source.contains("struct Params { values: array<vec4<f32>, 3>, };")
                && !source.contains("array<vec4<f32>, 3>;}"),
            "WGSL struct members require comma separators; generated source was:\n{source}"
        );
    }

    fn graph_parameter_snapshot_duplicate(
        id: GraphParameterId,
    ) -> Result<GraphParameterSnapshot, GraphParameterError> {
        GraphParameterSnapshot::try_new(vec![
            GraphParameterUpdate::new(id, GraphParameterValue::F32(1.0)),
            GraphParameterUpdate::new(id, GraphParameterValue::F32(2.0)),
        ])
    }
}

#[cfg(test)]
#[path = "gpu_tests.rs"]
mod tests;
