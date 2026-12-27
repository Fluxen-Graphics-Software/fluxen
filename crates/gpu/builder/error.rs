//! Typed construction and validation failures.

use std::{error::Error, fmt};

use crate::{
    Access, BufferId, BufferRangeError, BufferUsage, DescriptorError, PassId, ShaderId,
    TensorConversionExecutionError, TensorDescriptorError, TensorId, TextureId, TextureUsage,
    ZeroCopyError,
};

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
