use std::{error::Error, fmt};

use motionforge_core::{BufferError, ImageBuffer, PixelFormat};
use motionforge_fx::{EffectChain, EffectError};
use motionforge_gpu::{Executor, GraphError, RenderGraph};
use motionforge_wgpu::{WgpuBackend, WgpuBackendError};

/// Errors returned by the high-level frame pipeline.
#[derive(Debug)]
pub enum PipelineError {
    /// The input buffer is not a valid packed image.
    Input(BufferError),
    /// The first wgpu processor currently accepts RGBA8 host buffers only.
    UnsupportedInputFormat(PixelFormat),
    /// An effect could not build its graph passes.
    Effect(EffectError),
    /// The graph could not be validated.
    Graph(GraphError),
    /// The selected processor failed during GPU execution or readback.
    Backend(WgpuBackendError),
}

impl fmt::Display for PipelineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(error) => write!(formatter, "invalid pipeline input: {error}"),
            Self::UnsupportedInputFormat(format) => {
                write!(formatter, "unsupported high-level input format: {format:?}")
            }
            Self::Effect(error) => write!(formatter, "pipeline effect failed: {error}"),
            Self::Graph(error) => write!(formatter, "pipeline graph failed: {error}"),
            Self::Backend(error) => write!(formatter, "pipeline backend failed: {error}"),
        }
    }
}

impl Error for PipelineError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Input(error) => Some(error),
            Self::Effect(error) => Some(error),
            Self::Graph(error) => Some(error),
            Self::Backend(error) => Some(error),
            Self::UnsupportedInputFormat(_) => None,
        }
    }
}

impl From<BufferError> for PipelineError {
    fn from(error: BufferError) -> Self {
        Self::Input(error)
    }
}

impl From<EffectError> for PipelineError {
    fn from(error: EffectError) -> Self {
        Self::Effect(error)
    }
}

impl From<GraphError> for PipelineError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
}

impl From<WgpuBackendError> for PipelineError {
    fn from(error: WgpuBackendError) -> Self {
        Self::Backend(error)
    }
}

/// Execution boundary used by the high-level [`Pipeline`].
///
/// Implementors own backend resources and synchronization. The trait is called once per input
/// frame and is intentionally above the neutral graph [`motionforge_gpu::Backend`] contract, so a
/// custom processor can use a different upload, scheduling, or readback model without changing
/// the graph API.
pub trait FrameProcessor {
    /// Processor-specific failure type.
    type Error: Error + Send + Sync + 'static;

    /// Processes one owned input frame through the supplied effect chain.
    fn process(
        &mut self,
        input: ImageBuffer,
        effects: &mut EffectChain,
    ) -> Result<ImageBuffer, Self::Error>;
}

/// High-level effect composition and frame-processing facade.
///
/// Most applications should use this type instead of constructing a [`RenderGraph`] directly.
/// The processor remains a type parameter, so backend selection and custom implementations stay
/// statically dispatched.
pub struct Pipeline<P> {
    processor: P,
    effects: EffectChain,
}

impl<P> Pipeline<P> {
    /// Creates an empty pipeline around an application-owned processor.
    pub const fn new(processor: P) -> Self {
        Self {
            processor,
            effects: EffectChain::new(),
        }
    }

    /// Replaces the effect chain while retaining the processor and its resources.
    pub fn with_effects(mut self, effects: EffectChain) -> Self {
        self.effects = effects;
        self
    }

    /// Appends an effect to the pipeline.
    pub fn push<E: motionforge_fx::EffectNode + 'static>(&mut self, effect: E) -> &mut Self {
        self.effects.push(effect);
        self
    }

    /// Returns the number of configured effects.
    pub fn effect_count(&self) -> usize {
        self.effects.len()
    }

    /// Returns whether the pipeline has no effects.
    pub fn is_empty(&self) -> bool {
        self.effects.is_empty()
    }

    /// Resets temporal state held by configured effects.
    pub fn reset(&mut self) {
        self.effects.reset();
    }

    /// Processes one frame through the configured effect chain.
    pub fn process(&mut self, input: ImageBuffer) -> Result<ImageBuffer, P::Error>
    where
        P: FrameProcessor,
    {
        self.processor.process(input, &mut self.effects)
    }

    /// Borrows the processor for backend-specific configuration and diagnostics.
    pub const fn processor(&self) -> &P {
        &self.processor
    }

    /// Mutably borrows the processor for backend-specific configuration and diagnostics.
    pub const fn processor_mut(&mut self) -> &mut P {
        &mut self.processor
    }
}

/// A high-level pipeline backed by the stock wgpu processor.
pub type WgpuPipeline = Pipeline<WgpuProcessor>;

impl Pipeline<WgpuProcessor> {
    /// Creates an empty high-level pipeline with a headless wgpu backend.
    pub fn wgpu() -> Result<Self, PipelineError> {
        Ok(Self::new(WgpuProcessor::new()?))
    }
}

/// Wgpu implementation of the high-level frame processor.
pub struct WgpuProcessor {
    executor: Executor<WgpuBackend>,
}

impl WgpuProcessor {
    /// Creates a processor with a new headless wgpu backend.
    pub fn new() -> Result<Self, WgpuBackendError> {
        Ok(Self::with_backend(WgpuBackend::new()?))
    }

    /// Wraps an already configured wgpu backend.
    pub const fn with_backend(backend: WgpuBackend) -> Self {
        Self {
            executor: Executor::new(backend),
        }
    }

    /// Borrows the underlying backend for diagnostics and configuration.
    pub const fn backend(&self) -> &WgpuBackend {
        self.executor.backend()
    }

    /// Mutably borrows the underlying backend for diagnostics and configuration.
    pub const fn backend_mut(&mut self) -> &mut WgpuBackend {
        self.executor.backend_mut()
    }
}

impl FrameProcessor for WgpuProcessor {
    type Error = PipelineError;

    fn process(
        &mut self,
        input: ImageBuffer,
        effects: &mut EffectChain,
    ) -> Result<ImageBuffer, Self::Error> {
        input.validate()?;
        if input.pixel_format != PixelFormat::Rgba8 {
            return Err(PipelineError::UnsupportedInputFormat(input.pixel_format));
        }

        let descriptor = input.as_frame_desc();
        let mut graph = RenderGraph::new();
        let source = graph.import_texture(descriptor.image)?;
        graph.add_upload(source, input.pixels.clone())?;
        let output = effects.build(&mut graph, source)?;
        let plan = graph.finish()?;
        self.executor.execute(&descriptor, &plan)?;
        let pixels =
            self.executor
                .backend_mut()
                .readback_rgba8(output, input.width, input.height)?;
        ImageBuffer::rgba8(input.width, input.height, pixels, input.color).map_err(Into::into)
    }
}
