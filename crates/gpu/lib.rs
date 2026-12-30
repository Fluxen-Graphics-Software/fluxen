//! Backend-neutral render graph and execution contracts for Fluxen.
//!
//! This crate contains no concrete GPU API. Backend implementations own physical resources and
//! interpret the immutable plans produced here.

use std::{
    collections::HashSet,
    error::Error,
    fmt,
    hash::{Hash, Hasher},
};

mod allocation;
mod builder;
mod execution;
mod fusion;
mod interop;
mod optimizer;
mod schedule;
mod segmented;
mod tiling;
/// Deterministic execution tracing for graph and backend tests.
pub mod trace;

pub use allocation::{
    AllocationAliasDecision, AllocationAliasError, AllocationClass, AllocationInspection,
    AllocationPlan, AllocationResource, AllocationReuseLevel, AllocationSlot, AllocationSlotId,
    KnownPayloadEstimate, KnownPayloadEstimateError, ResourceAllocation, ResourceLifetime,
    TextureAllocationInspection, TextureLifetime,
};
pub use builder::{GraphError, GraphNode, RenderGraph};
pub use execution::{
    AllocationCapabilities, AllocationCapability, AllocationCapabilityUnavailable,
    AllocationReport, Backend, BackendCapabilities, ExecutionReport, Executor,
    FusionExecutionReport, ProviderExecutionReport, ReportUnavailable, ReportValue,
    SubmissionStatus, TileExecutionError, TileExecutionReport,
};
#[cfg(test)]
use fusion::{FUSED_EXPOSURE_GAMMA_WGSL, generate_fused_wgsl};
pub use fusion::{
    FusionBarrier, FusionCandidate, FusionExplanation, FusionReport, PointwiseAlphaBehavior,
    PointwiseEvaluationError, PointwiseFusionError, PointwiseNumericDomain, PointwiseOperation,
    PointwisePrecision, PointwiseSemantics, evaluate_fused_pointwise,
};
pub use interop::*;
pub use optimizer::OptimizationReport;
use schedule::ScheduledStep;
pub use schedule::{PlanStep, PlanSteps, StepId};
pub use segmented::{
    ExecutionSegment, ExternalExecutionState, ExternalPassExecutor, ExternalResourceLease,
    HostStagedExecution, HostStagedExecutionWithBridge, HostTensorBridge, SegmentedEvent,
    SegmentedExecution, SegmentedExecutionError, SegmentedExecutionReport, SegmentedExecutor,
};
pub use tiling::{
    AutoTilePolicy, AutoTilePolicyError, ExecutionSelection, ExecutionSelectionError, TileDispatch,
    TileExecutionPlan, TileLoweringError, TilePass, TilePassCompatibility, TilePassRejection,
    TilePlanError,
};
pub use trace::TraceExternalExecutor;
pub use trace::{TraceBackend, TraceEncoder, TraceError, TraceEvent, TraceSubmission};

pub use fluxen_core::{
    AlphaMode, BorderPolicy, BufferDesc, BufferRange, BufferRangeError, BufferUsage, ColorMetadata,
    ColorSpace, DescriptorError, Extent, FrameDesc, ImageDesc, PixelFormat, ResourceDimension, Roi,
    ScalarType, TensorLayout, TextureDesc, TextureUsage, TileGrid, TileGridError, TileShape,
    TileWindow, Timestamp,
};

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
            graph_id: graph.graph_id(),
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
    steps: Vec<ScheduledStep>,
    tensor_conversions: Vec<TensorConversionPass>,
    shader_sources: Vec<(ShaderId, String)>,
    pointwise_semantics: Vec<(ShaderId, PointwiseSemantics)>,
    fused_operations: Vec<(ShaderId, Vec<PointwiseOperation>)>,
    selected_textures: Vec<TextureId>,
    history_textures: Vec<TextureId>,
    runtime_repeat_regions: Vec<RuntimeRepeatRegion>,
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
            .get(tensor.index() as usize)
            .filter(|resource| resource.id == tensor)
    }

    /// Returns image/tensor conversion declarations in graph attachment order.
    pub fn tensor_conversions(&self) -> &[TensorConversionPass] {
        &self.tensor_conversions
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
        self.passes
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
            .collect()
    }

    /// Takes the host payload for one texture upload while retaining the upload pass.
    ///
    /// This is intended for hosts that retain a reusable graph plan but keep dynamic frame
    /// payloads separately. The pass remains present with an empty payload and can be restored
    /// with [`Self::replace_upload`].
    pub fn take_upload(&mut self, texture: TextureId) -> Result<Vec<u8>, GraphError> {
        self.upload_payload_mut(texture).map(std::mem::take)
    }

    fn upload_payload_mut(&mut self, texture: TextureId) -> Result<&mut Vec<u8>, GraphError> {
        self.passes
            .iter_mut()
            .find_map(|pass| match pass {
                Pass::Upload {
                    texture: target,
                    data,
                } if *target == texture => Some(data),
                _ => None,
            })
            .ok_or(GraphError::MissingUpload { texture })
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
        Ok(std::mem::replace(self.upload_payload_mut(texture)?, data))
    }

    /// Returns whether a logical resource is a persistent history input.
    pub fn is_history_texture(&self, texture: TextureId) -> bool {
        self.history_textures.contains(&texture)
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
        for step in self.steps() {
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
