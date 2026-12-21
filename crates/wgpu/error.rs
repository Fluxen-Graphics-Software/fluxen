use fluxen_core::{Extent, PixelFormat, ResourceDimension, Roi, TextureDesc};
use fluxen_gpu::{
    BufferId, GraphParameterError, HostTensorPayloadError, TensorConversionExecutionError,
    TensorConversionKind, TensorDescriptorError, TensorId, TensorLayout, TextureId,
};
use std::{error::Error, fmt};

/// Errors returned by the plan-driven wgpu backend.
#[derive(Debug)]
pub enum WgpuBackendError {
    /// The wgpu context could not be created.
    Context(String),
    /// The input frame descriptor is invalid.
    InvalidFrame(fluxen_core::DescriptorError),
    /// The persistent history descriptor is invalid.
    InvalidHistoryDescriptor(fluxen_core::DescriptorError),
    /// A persistent history ring must contain at least one slot.
    InvalidHistoryCapacity,
    /// A graph buffer descriptor is invalid.
    InvalidBufferDescriptor(fluxen_core::DescriptorError),
    /// A graph resource is not available to the backend.
    UnknownTexture {
        /// Identifier of the unavailable texture.
        texture: TextureId,
    },
    /// A transient texture shared its allocation slot with another logical texture and cannot
    /// be read back after submission because its contents may have been overwritten.
    TransientTextureAliased {
        /// Identifier of the aliased transient texture.
        texture: TextureId,
    },
    /// A graph buffer is not available to the backend.
    UnknownBuffer {
        /// Identifier of the unavailable buffer.
        buffer: BufferId,
    },
    /// A readback request does not match the declared texture extent.
    ReadbackExtent {
        /// Texture being copied.
        texture: TextureId,
        /// Declared texture extent.
        expected: Extent,
        /// Requested copy extent.
        actual: Extent,
    },
    /// A regional texture readback extends beyond the declared source texture.
    ReadbackRegionOutOfBounds {
        /// Texture being copied.
        texture: TextureId,
        /// Requested source-image region.
        region: Roi,
        /// Declared source texture extent.
        source_extent: Extent,
    },
    /// A readback size overflowed the host representation.
    ReadbackTooLarge {
        /// Identifier of the texture being read back.
        texture: TextureId,
    },
    /// A frame slot or encoder is no longer available.
    NoActiveFrame,
    /// A test-only hook rejected the next queue submission before it reached wgpu.
    #[cfg(feature = "internal-candidate-tests")]
    InjectedSubmitFailure,
    /// The backend reached its configured frame-slot limit.
    TooManyInFlightFrames {
        /// Configured maximum number of in-flight frames.
        limit: usize,
    },
    /// The backend was configured with an invalid frame-slot limit.
    InvalidMaxInFlight,
    /// A graph pass requires an operation not supported by this initial backend slice.
    UnsupportedPass {
        /// Label of the unsupported pass.
        label: String,
    },
    /// A runtime repeat region remained active after its proven execution bound.
    RuntimeRepeatLimitExceeded,
    /// A tensor conversion requires an explicit host boundary not owned by this backend slice.
    UnsupportedTensorConversion {
        /// Conversion label.
        label: String,
        /// Conversion direction.
        kind: TensorConversionKind,
        /// Stable reason for the capability boundary.
        reason: &'static str,
    },
    /// Tiled execution requires a backend tile-coordinate ABI not implemented by this slice.
    UnsupportedTileExecution {
        /// Zero-based render-plan pass index that requested tiled execution.
        pass_index: usize,
        /// Human-readable render-plan pass label.
        label: String,
        /// Stable capability-boundary reason.
        reason: &'static str,
    },
    /// The neutral conversion contract was invalid at the backend boundary.
    InvalidTensorConversion(TensorConversionExecutionError),
    /// A frame-scoped graph parameter snapshot or pass slot is invalid.
    GraphParameter(GraphParameterError),
    /// The host bridge received a tensor descriptor that cannot be represented by this backend.
    InvalidHostTensorDescriptor(TensorDescriptorError),
    /// A host tensor payload failed descriptor or byte-length validation.
    HostTensorPayload(HostTensorPayloadError),
    /// A host tensor payload has a byte length different from the target image.
    HostTensorByteLength {
        /// Required payload size in bytes.
        expected: usize,
        /// Supplied payload size in bytes.
        actual: usize,
    },
    /// The host bridge supports only the contiguous NHWC image layout in this slice.
    UnsupportedHostTensorLayout {
        /// Layout requested for the host tensor.
        layout: TensorLayout,
    },
    /// A readback was requested while another bridge ticket was still active.
    HostTensorBridgeAlreadyPending,
    /// A readback was polled without first preparing a ticket.
    HostTensorBridgeNotPrepared,
    /// A bridge ticket was polled for a different logical tensor.
    HostTensorBridgeTensorMismatch {
        /// Tensor associated with the prepared ticket.
        expected: TensorId,
        /// Tensor requested by the poll.
        actual: TensorId,
    },
    /// A graph texture is outside the supported format or dimension slice.
    UnsupportedTexture {
        /// Requested texture dimensionality.
        dimension: ResourceDimension,
        /// Requested texture format.
        format: PixelFormat,
    },
    /// A texture extent exceeds the limits enabled on the created wgpu device.
    TextureTooLarge {
        /// Requested texture dimensionality.
        dimension: ResourceDimension,
        /// Requested texture extent.
        requested: Extent,
        /// Maximum extent supported for the requested dimensionality.
        maximum: Extent,
    },
    /// A compute dispatch exceeds the created device's workgroup limit on one axis.
    WorkgroupsTooLarge {
        /// Human-readable pass label.
        label: String,
        /// Zero-based workgroup axis (x, y, or z).
        axis: usize,
        /// Requested number of workgroups on this axis.
        requested: u32,
        /// Maximum number of workgroups supported on this axis.
        maximum: u32,
    },
    /// An indirect dispatch command is unaligned or its 12-byte arguments exceed the buffer.
    InvalidIndirectDispatch,
    /// No shader source is registered for a logical shader ID.
    UnknownShader(String),
    /// Readback mapping failed.
    Map(String),
    /// Device polling failed.
    Poll(String),
    /// The runtime completion callback disappeared before reporting completion.
    SubmissionLost,
    /// A history copy was requested before any frame had been written.
    HistoryEmpty,
    /// A graph references a history texture without a backend binding.
    UnboundHistory {
        /// Identifier of the history texture without a binding.
        texture: TextureId,
    },
    /// A history copy source and destination do not have matching descriptors.
    HistoryDescriptorMismatch {
        /// Descriptor requested when the history was allocated.
        expected: TextureDesc,
        /// Descriptor found on the frame resource.
        actual: TextureDesc,
    },
    /// A storage-buffer allocation requested zero bytes.
    InvalidStorageBufferSize,
    /// A storage-buffer allocation exceeds the created device's binding limit.
    StorageBufferTooLarge {
        /// Requested buffer size in bytes.
        size: u64,
        /// Device binding limit in bytes.
        maximum: u64,
    },
    /// A compute pass declares more storage buffers than the created device permits.
    StorageBindingsTooLarge {
        /// Human-readable pass label.
        label: String,
        /// Number of storage bindings requested by the pass.
        requested: usize,
        /// Maximum storage bindings supported per shader stage.
        maximum: u32,
    },
    /// A required storage-buffer usage flag was not declared.
    StorageBufferUsage {
        /// Name of the required buffer usage.
        required: &'static str,
    },
    /// A storage-buffer range is outside the allocation.
    StorageBufferRange,
    /// A buffer copy range is not aligned to the wgpu copy requirement.
    StorageBufferCopyAlignment,
    /// A storage dispatch has no bindings.
    EmptyStorageBindings,
    /// A storage dispatch has a zero workgroup dimension.
    InvalidStorageWorkgroups,
    /// An iterative storage dispatch requested no iterations.
    InvalidStorageIterations,
    /// A completed buffer cannot be decoded as the requested typed value.
    ReadbackType {
        /// Name of the requested decoded type.
        type_name: &'static str,
        /// Length of the readback in bytes.
        byte_length: usize,
    },
}

impl fmt::Display for WgpuBackendError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Context(error) => write!(formatter, "GPU context failed: {error}"),
            Self::InvalidFrame(error) => write!(formatter, "invalid frame: {error}"),
            Self::InvalidHistoryDescriptor(error) => {
                write!(formatter, "invalid temporal history descriptor: {error}")
            }
            Self::InvalidHistoryCapacity => {
                formatter.write_str("temporal history capacity must be positive")
            }
            Self::InvalidBufferDescriptor(error) => write!(formatter, "invalid buffer: {error}"),
            Self::UnknownTexture { texture } => write!(formatter, "unknown texture {texture:?}"),
            Self::TransientTextureAliased { texture } => write!(
                formatter,
                "texture {texture:?} shared a transient allocation and is unavailable for late readback"
            ),
            Self::UnknownBuffer { buffer } => write!(formatter, "unknown buffer {buffer:?}"),
            Self::ReadbackExtent {
                texture,
                expected,
                actual,
            } => write!(
                formatter,
                "readback for texture {texture:?} requested {actual:?}, expected {expected:?}"
            ),
            Self::ReadbackRegionOutOfBounds {
                texture,
                region,
                source_extent,
            } => write!(
                formatter,
                "readback region {region:?} for texture {texture:?} exceeds source extent {source_extent:?}"
            ),
            Self::ReadbackTooLarge { texture } => {
                write!(formatter, "readback for texture {texture:?} is too large")
            }
            Self::NoActiveFrame => formatter.write_str("no active frame resources are available"),
            #[cfg(feature = "internal-candidate-tests")]
            Self::InjectedSubmitFailure => {
                formatter.write_str("injected queue submission rejection")
            }
            Self::TooManyInFlightFrames { limit } => {
                write!(formatter, "maximum in-flight frame count reached ({limit})")
            }
            Self::InvalidMaxInFlight => {
                formatter.write_str("maximum in-flight frame count must be positive")
            }
            Self::UnsupportedPass { label } => write!(formatter, "unsupported pass: {label}"),
            Self::RuntimeRepeatLimitExceeded => {
                formatter.write_str("runtime repeat region exceeded its proven work bound")
            }
            Self::UnsupportedTensorConversion {
                label,
                kind,
                reason,
            } => write!(
                formatter,
                "unsupported tensor conversion {label:?} ({kind:?}): {reason}"
            ),
            Self::UnsupportedTileExecution {
                pass_index,
                label,
                reason,
            } => {
                write!(
                    formatter,
                    "unsupported tiled execution for pass {pass_index} ({label:?}): {reason}"
                )
            }
            Self::InvalidTensorConversion(error) => {
                write!(
                    formatter,
                    "invalid tensor conversion at wgpu boundary: {error}"
                )
            }
            Self::GraphParameter(error) => {
                write!(formatter, "invalid frame-scoped graph parameter: {error}")
            }
            Self::InvalidHostTensorDescriptor(error) => {
                write!(formatter, "invalid host tensor descriptor: {error}")
            }
            Self::HostTensorPayload(error) => {
                write!(formatter, "invalid host tensor payload: {error}")
            }
            Self::HostTensorByteLength { expected, actual } => write!(
                formatter,
                "host tensor has {actual} bytes, expected {expected}"
            ),
            Self::UnsupportedHostTensorLayout { layout } => {
                write!(formatter, "unsupported host tensor layout {layout:?}")
            }
            Self::HostTensorBridgeAlreadyPending => {
                formatter.write_str("host tensor bridge already owns a pending readback")
            }
            Self::HostTensorBridgeNotPrepared => {
                formatter.write_str("host tensor bridge has no prepared readback")
            }
            Self::HostTensorBridgeTensorMismatch { expected, actual } => write!(
                formatter,
                "host tensor bridge ticket is for {expected:?}, not {actual:?}"
            ),
            Self::UnsupportedTexture { dimension, format } => {
                write!(formatter, "unsupported texture {dimension:?} {format:?}")
            }
            Self::TextureTooLarge {
                dimension,
                requested,
                maximum,
            } => write!(
                formatter,
                "texture extent {requested:?} exceeds {dimension:?} device limit {maximum:?}"
            ),
            Self::WorkgroupsTooLarge {
                label,
                axis,
                requested,
                maximum,
            } => write!(
                formatter,
                "compute pass `{label}` requests {requested} workgroups on axis {axis}, device limit is {maximum}"
            ),
            Self::InvalidIndirectDispatch => formatter
                .write_str("indirect dispatch arguments must be aligned and fit in the buffer"),
            Self::UnknownShader(shader) => write!(formatter, "unknown shader: {shader}"),
            Self::Map(error) => write!(formatter, "readback mapping failed: {error}"),
            Self::Poll(error) => write!(formatter, "device polling failed: {error}"),
            Self::SubmissionLost => formatter.write_str("GPU submission completion was lost"),
            Self::HistoryEmpty => formatter.write_str("temporal history has no written frame"),
            Self::UnboundHistory { texture } => {
                write!(
                    formatter,
                    "history texture {texture:?} has no backend binding"
                )
            }
            Self::HistoryDescriptorMismatch { expected, actual } => write!(
                formatter,
                "temporal history descriptor {expected:?} does not match frame descriptor {actual:?}"
            ),
            Self::InvalidStorageBufferSize => {
                formatter.write_str("storage-buffer size must be greater than zero")
            }
            Self::StorageBufferTooLarge { size, maximum } => write!(
                formatter,
                "storage-buffer size {size} exceeds adapter maximum {maximum}"
            ),
            Self::StorageBindingsTooLarge {
                label,
                requested,
                maximum,
            } => write!(
                formatter,
                "pass {label:?} requests {requested} storage bindings, exceeding adapter maximum {maximum}"
            ),
            Self::StorageBufferUsage { required } => {
                write!(formatter, "GPU buffer is missing required usage {required}")
            }
            Self::StorageBufferRange => {
                formatter.write_str("storage-buffer range is out of bounds")
            }
            Self::StorageBufferCopyAlignment => {
                formatter.write_str("storage-buffer copy range must be 4-byte aligned")
            }
            Self::EmptyStorageBindings => formatter.write_str("storage dispatch has no bindings"),
            Self::InvalidStorageWorkgroups => {
                formatter.write_str("storage dispatch workgroup dimensions must be non-zero")
            }
            Self::InvalidStorageIterations => {
                formatter.write_str("storage dispatch iteration count must be positive")
            }
            Self::ReadbackType {
                type_name,
                byte_length,
            } => write!(
                formatter,
                "cannot decode {byte_length} readback bytes as {type_name} values"
            ),
        }
    }
}

impl Error for WgpuBackendError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::InvalidTensorConversion(error) => Some(error),
            Self::GraphParameter(error) => Some(error),
            Self::InvalidHostTensorDescriptor(error) => Some(error),
            Self::HostTensorPayload(error) => Some(error),
            _ => None,
        }
    }
}
