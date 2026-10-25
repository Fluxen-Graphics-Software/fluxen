use motionforge_core::{Extent, PixelFormat, ResourceDimension, TextureDesc};
use motionforge_gpu::TextureId;
use std::{error::Error, fmt};

/// Errors returned by the plan-driven wgpu backend.
#[derive(Debug)]
pub enum WgpuBackendError {
    /// The wgpu context could not be created.
    Context(String),
    /// The input frame descriptor is invalid.
    InvalidFrame(motionforge_core::DescriptorError),
    /// The persistent history descriptor is invalid.
    InvalidHistoryDescriptor(motionforge_core::DescriptorError),
    /// A persistent history ring must contain at least one slot.
    InvalidHistoryCapacity,
    /// A graph resource is not available to the backend.
    UnknownTexture { texture: TextureId },
    /// A readback request does not match the declared texture extent.
    ReadbackExtent {
        /// Texture being copied.
        texture: TextureId,
        /// Declared texture extent.
        expected: Extent,
        /// Requested copy extent.
        actual: Extent,
    },
    /// A readback size overflowed the host representation.
    ReadbackTooLarge { texture: TextureId },
    /// A frame slot or encoder is no longer available.
    NoActiveFrame,
    /// The backend reached its configured frame-slot limit.
    TooManyInFlightFrames { limit: usize },
    /// The backend was configured with an invalid frame-slot limit.
    InvalidMaxInFlight,
    /// A graph pass requires an operation not supported by this initial backend slice.
    UnsupportedPass { label: String },
    /// A graph texture is outside the supported format or dimension slice.
    UnsupportedTexture {
        /// Requested texture dimensionality.
        dimension: ResourceDimension,
        /// Requested texture format.
        format: PixelFormat,
    },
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
    UnboundHistory { texture: TextureId },
    /// A history copy source and destination do not have matching descriptors.
    HistoryDescriptorMismatch {
        /// Descriptor requested when the history was allocated.
        expected: TextureDesc,
        /// Descriptor found on the frame resource.
        actual: TextureDesc,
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
            Self::UnknownTexture { texture } => write!(formatter, "unknown texture {texture:?}"),
            Self::ReadbackExtent {
                texture,
                expected,
                actual,
            } => write!(
                formatter,
                "readback for texture {texture:?} requested {actual:?}, expected {expected:?}"
            ),
            Self::ReadbackTooLarge { texture } => {
                write!(formatter, "readback for texture {texture:?} is too large")
            }
            Self::NoActiveFrame => formatter.write_str("no active frame resources are available"),
            Self::TooManyInFlightFrames { limit } => {
                write!(formatter, "maximum in-flight frame count reached ({limit})")
            }
            Self::InvalidMaxInFlight => {
                formatter.write_str("maximum in-flight frame count must be positive")
            }
            Self::UnsupportedPass { label } => write!(formatter, "unsupported pass: {label}"),
            Self::UnsupportedTexture { dimension, format } => {
                write!(formatter, "unsupported texture {dimension:?} {format:?}")
            }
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
        }
    }
}

impl Error for WgpuBackendError {}
