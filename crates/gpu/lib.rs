//! Backend-neutral render graph and execution contracts for MotionForge.
//!
//! This crate contains no concrete GPU API. Backend implementations own physical resources and
//! interpret the immutable plans produced here.

use std::{collections::HashMap, error::Error, fmt};

pub use motionforge_core::{
    AlphaMode, ColorMetadata, ColorSpace, DescriptorError, Extent, FrameDesc, PixelFormat,
    ResourceDimension, TextureDesc, TextureUsage, Timestamp,
};

/// A graph-local identifier for a logical texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureId(u32);

impl TextureId {
    /// Returns the stable numeric value of this graph-local identifier.
    pub const fn index(self) -> u32 {
        self.0
    }
}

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
    /// A compute dispatch.
    Compute(ComputePass),
}

/// A graph-local logical texture declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureResource {
    /// Graph-local resource identifier.
    pub id: TextureId,
    /// Resource descriptor requested by the graph.
    pub desc: TextureDesc,
    /// Whether the resource is supplied by the caller rather than allocated by the graph.
    pub external: bool,
}

/// An immutable validated execution plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderPlan {
    textures: Vec<TextureResource>,
    passes: Vec<Pass>,
}

impl RenderPlan {
    /// Returns all logical textures in declaration order.
    pub fn textures(&self) -> &[TextureResource] {
        &self.textures
    }

    /// Returns all passes in execution order.
    pub fn passes(&self) -> &[Pass] {
        &self.passes
    }
}

/// A mutable builder for graph-local resources and passes.
#[derive(Default)]
pub struct RenderGraph {
    textures: Vec<TextureResource>,
    passes: Vec<Pass>,
}

impl RenderGraph {
    /// Creates an empty graph.
    pub const fn new() -> Self {
        Self {
            textures: Vec::new(),
            passes: Vec::new(),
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
        });
        Ok(id)
    }

    /// Returns the descriptor of a declared logical texture.
    pub fn texture_desc(&self, texture: TextureId) -> Option<TextureDesc> {
        self.textures
            .get(texture.0 as usize)
            .filter(|resource| resource.id == texture)
            .map(|resource| resource.desc)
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

    /// Adds an explicit tightly packed upload operation for an RGBA8 texture.
    pub fn add_upload(&mut self, texture: TextureId, data: Vec<u8>) -> Result<PassId, GraphError> {
        let resource = self
            .textures
            .get(texture.0 as usize)
            .filter(|resource| resource.id == texture)
            .ok_or(GraphError::UnknownTexture { texture })?;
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

    /// Validates and freezes the graph into an immutable render plan.
    pub fn finish(self) -> Result<RenderPlan, GraphError> {
        let mut last_writer = HashMap::new();
        for (index, pass) in self.passes.iter().enumerate() {
            match pass {
                Pass::Upload { texture, .. } => {
                    last_writer.insert(*texture, index);
                }
                Pass::Compute(compute) => {
                    for texture in &compute.reads {
                        let imported = self
                            .textures
                            .get(texture.0 as usize)
                            .is_some_and(|resource| resource.external);
                        if !imported && !last_writer.contains_key(texture) {
                            return Err(GraphError::ReadBeforeWrite { texture: *texture });
                        }
                    }
                    for texture in &compute.writes {
                        last_writer.insert(*texture, index);
                    }
                }
            }
        }

        Ok(RenderPlan {
            textures: self.textures,
            passes: self.passes,
        })
    }

    fn has_texture(&self, id: TextureId) -> bool {
        self.textures
            .get(id.0 as usize)
            .is_some_and(|resource| resource.id == id)
    }
}

/// Errors returned while building or validating a render graph.
#[derive(Debug, PartialEq, Eq)]
pub enum GraphError {
    /// A resource descriptor is invalid.
    InvalidDescriptor(DescriptorError),
    /// A pass references a resource that is not declared in this graph.
    UnknownTexture { texture: TextureId },
    /// A compute pass has a zero workgroup dimension.
    ZeroDispatch { label: String },
    /// A pass declares a resource as both read and write.
    ReadWriteAlias { label: String },
    /// A pass reads a resource before any pass writes it.
    ReadBeforeWrite { texture: TextureId },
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
}

impl fmt::Display for GraphError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDescriptor(error) => {
                write!(formatter, "invalid graph descriptor: {error}")
            }
            Self::UnknownTexture { texture } => write!(formatter, "unknown texture {texture:?}"),
            Self::ZeroDispatch { label } => {
                write!(formatter, "pass {label:?} has a zero dispatch dimension")
            }
            Self::ReadWriteAlias { label } => write!(
                formatter,
                "pass {label:?} reads and writes the same texture"
            ),
            Self::ReadBeforeWrite { texture } => write!(
                formatter,
                "texture {texture:?} is read before it is written"
            ),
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
        }
    }
}

impl Error for GraphError {}

/// A backend that can execute a validated neutral plan.
pub trait Backend {
    /// Backend-specific error type.
    type Error: Error + Send + Sync + 'static;
    /// Backend-specific command encoder.
    type Encoder;
    /// Backend-specific completion token.
    type Submission;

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
        self.backend.execute_plan(plan, &mut encoder)?;
        self.backend.submit(encoder)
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
mod tests {
    use super::*;

    fn texture(usage: TextureUsage) -> TextureDesc {
        TextureDesc::rgba8_2d(8, 8, usage)
    }

    #[test]
    fn freezes_a_valid_compute_plan() {
        let mut graph = RenderGraph::new();
        let output = graph
            .create_texture(texture(TextureUsage::STORAGE))
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "fill".into(),
                shader: ShaderId::new("fill"),
                reads: vec![],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![],
            })
            .unwrap();

        let plan = graph.finish().unwrap();
        assert_eq!(plan.textures().len(), 1);
        assert_eq!(plan.passes().len(), 1);
    }

    #[test]
    fn rejects_read_before_write() {
        let mut graph = RenderGraph::new();
        let texture = graph
            .create_texture(texture(TextureUsage::SAMPLED))
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "read".into(),
                shader: ShaderId::new("read"),
                reads: vec![texture],
                writes: vec![],
                workgroups: [1, 1, 1],
                parameters: vec![],
            })
            .unwrap();

        assert_eq!(graph.finish(), Err(GraphError::ReadBeforeWrite { texture }));
    }

    #[test]
    fn permits_reads_from_imported_resources() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(texture(TextureUsage::SAMPLED))
            .unwrap();
        let output = graph
            .create_texture(texture(TextureUsage::STORAGE))
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "copy".into(),
                shader: ShaderId::new("copy"),
                reads: vec![input],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![],
            })
            .unwrap();

        assert!(graph.finish().is_ok());
    }

    struct RecordingBackend {
        begin_count: usize,
        encode_count: usize,
        submit_count: usize,
    }

    impl Backend for RecordingBackend {
        type Error = std::convert::Infallible;
        type Encoder = usize;
        type Submission = usize;

        fn begin_frame(&mut self, _frame: &FrameDesc) -> Result<Self::Encoder, Self::Error> {
            self.begin_count += 1;
            Ok(0)
        }

        fn execute_plan(
            &mut self,
            plan: &RenderPlan,
            encoder: &mut Self::Encoder,
        ) -> Result<(), Self::Error> {
            self.encode_count += plan.passes().len();
            *encoder += plan.passes().len();
            Ok(())
        }

        fn submit(&mut self, encoder: Self::Encoder) -> Result<Self::Submission, Self::Error> {
            self.submit_count += 1;
            Ok(encoder)
        }

        fn poll_submission(
            &mut self,
            _submission: &mut Self::Submission,
        ) -> Result<SubmissionStatus, Self::Error> {
            Ok(SubmissionStatus::Ready)
        }
    }

    #[test]
    fn executor_submits_a_complete_plan_once() {
        let mut graph = RenderGraph::new();
        let output = graph
            .create_texture(texture(TextureUsage::STORAGE))
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "first".into(),
                shader: ShaderId::new("first"),
                reads: vec![],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![],
            })
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "second".into(),
                shader: ShaderId::new("second"),
                reads: vec![output],
                writes: vec![],
                workgroups: [1, 1, 1],
                parameters: vec![],
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: texture(TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        let mut executor = Executor::new(RecordingBackend {
            begin_count: 0,
            encode_count: 0,
            submit_count: 0,
        });

        assert_eq!(executor.execute(&frame, &plan), Ok(2));
        assert_eq!(executor.backend().begin_count, 1);
        assert_eq!(executor.backend().encode_count, 2);
        assert_eq!(executor.backend().submit_count, 1);
    }
}
