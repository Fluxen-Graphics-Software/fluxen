use std::{error::Error, fmt};

#[cfg(feature = "wgpu")]
use std::collections::VecDeque;

use motionforge_core::{BufferError, Frame, FrameError, ImageBuffer};
use motionforge_fx::{EffectChain, EffectError};
use motionforge_gpu::GraphError;

#[cfg(feature = "wgpu")]
use motionforge_core::{ColorMetadata, PixelFormat, TemporalRequirements, TextureDesc};
#[cfg(feature = "wgpu")]
use motionforge_gpu::{Executor, RenderGraph, RenderPlan, SubmissionStatus, TextureId};
#[cfg(feature = "wgpu")]
use motionforge_wgpu::{ReadbackTicket, WgpuBackend, WgpuBackendError, WgpuSubmission};

#[cfg(feature = "wgpu")]
const HIGH_LEVEL_IN_FLIGHT: usize = 3;

/// Errors returned by the high-level frame pipeline.
#[derive(Debug)]
pub enum PipelineError {
    /// The input buffer is not a valid packed image.
    Input(BufferError),
    /// The first wgpu processor currently accepts RGBA8 host buffers only.
    #[cfg(feature = "wgpu")]
    UnsupportedInputFormat(PixelFormat),
    /// An effect could not build its graph passes.
    Effect(EffectError),
    /// The graph could not be validated.
    Graph(GraphError),
    /// The selected processor failed during GPU execution or readback.
    #[cfg(feature = "wgpu")]
    Backend(WgpuBackendError),
    /// Processed frame metadata could not be validated.
    Frame(FrameError),
}

impl fmt::Display for PipelineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(error) => write!(formatter, "invalid pipeline input: {error}"),
            #[cfg(feature = "wgpu")]
            Self::UnsupportedInputFormat(format) => {
                write!(formatter, "unsupported high-level input format: {format:?}")
            }
            Self::Effect(error) => write!(formatter, "pipeline effect failed: {error}"),
            Self::Graph(error) => write!(formatter, "pipeline graph failed: {error}"),
            #[cfg(feature = "wgpu")]
            Self::Backend(error) => write!(formatter, "pipeline backend failed: {error}"),
            Self::Frame(error) => write!(formatter, "pipeline frame failed: {error}"),
        }
    }
}

impl Error for PipelineError {}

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

#[cfg(feature = "wgpu")]
impl From<WgpuBackendError> for PipelineError {
    fn from(error: WgpuBackendError) -> Self {
        Self::Backend(error)
    }
}

impl From<FrameError> for PipelineError {
    fn from(error: FrameError) -> Self {
        Self::Frame(error)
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
        effects: &mut crate::effects::EffectChain,
    ) -> Result<ImageBuffer, Self::Error>;

    /// Processes a finite image batch in input order.
    ///
    /// Custom processors may override this method to provide bounded in-flight execution. The
    /// default keeps the contract backend-neutral by processing one image at a time.
    fn process_frames<I>(
        &mut self,
        frames: I,
        effects: &mut crate::effects::EffectChain,
    ) -> Result<Vec<ImageBuffer>, Self::Error>
    where
        I: IntoIterator<Item = ImageBuffer>,
    {
        frames
            .into_iter()
            .map(|frame| self.process(frame, effects))
            .collect()
    }

    /// Invalidates processor-owned compiled state after pipeline configuration changes.
    ///
    /// Processors that cache a graph or another execution plan should override this hook. The
    /// default keeps custom processors source-compatible and is appropriate for processors that
    /// derive all execution state directly from the supplied effect chain.
    fn invalidate_cache(&mut self) {}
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

impl<P: FrameProcessor> Pipeline<P> {
    /// Creates an empty pipeline around an application-owned processor.
    pub const fn new(processor: P) -> Self {
        Self {
            processor,
            effects: EffectChain::new(),
        }
    }

    /// Replaces the effect chain while retaining the processor and its resources.
    pub fn with_effects(mut self, effects: crate::effects::EffectChain) -> Self {
        self.effects = effects;
        self.processor.invalidate_cache();
        self
    }

    /// Appends an effect to the pipeline.
    pub fn push<E: crate::effects::EffectNode + 'static>(&mut self, effect: E) -> &mut Self {
        self.effects.push(effect);
        self.processor.invalidate_cache();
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
        self.processor.invalidate_cache();
    }

    /// Processes one frame through the configured effect chain and waits for its readback.
    ///
    /// Use this latency-oriented method for still images, previews, interactive controls, and
    /// callers that need one result immediately. It intentionally does not overlap this frame
    /// with a later frame.
    pub fn process(&mut self, input: ImageBuffer) -> Result<ImageBuffer, P::Error>
    where
        P: FrameProcessor,
    {
        self.processor.process(input, &mut self.effects)
    }

    /// Processes one frame while preserving its index and presentation timestamp.
    pub fn process_frame(&mut self, frame: Frame) -> Result<Frame, P::Error>
    where
        P: FrameProcessor,
        P::Error: From<FrameError>,
    {
        let index = frame.index;
        let timestamp = frame.timestamp;
        let image = self.process(frame.image)?;
        Frame::new(image, index, timestamp).map_err(Into::into)
    }

    /// Processes a frame stream incrementally and forwards completed frames to the caller.
    pub fn process_stream<I, F>(&mut self, frames: I, mut sink: F) -> Result<(), P::Error>
    where
        I: IntoIterator<Item = Frame>,
        F: FnMut(Frame) -> Result<(), P::Error>,
        P: FrameProcessor,
        P::Error: From<FrameError>,
    {
        for frame in frames {
            sink(self.process_frame(frame)?)?;
        }
        Ok(())
    }

    /// Processes a finite image batch while preserving input order.
    pub fn process_frames<I>(&mut self, frames: I) -> Result<Vec<ImageBuffer>, P::Error>
    where
        I: IntoIterator<Item = ImageBuffer>,
        P: FrameProcessor,
    {
        self.processor.process_frames(frames, &mut self.effects)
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
#[cfg(feature = "wgpu")]
pub type WgpuPipeline = Pipeline<WgpuProcessor>;

#[cfg(feature = "wgpu")]
impl Pipeline<WgpuProcessor> {
    /// Creates an empty high-level pipeline with a headless wgpu backend.
    pub fn wgpu() -> Result<Self, PipelineError> {
        Ok(Self::new(WgpuProcessor::new()?))
    }
}

/// Wgpu implementation of the high-level frame processor.
#[cfg(feature = "wgpu")]
pub struct WgpuProcessor {
    executor: Executor<WgpuBackend>,
    compiled_plan: Option<CompiledPipelinePlan>,
    pending: VecDeque<PendingHighLevelFrame>,
    batch_capacity: usize,
}

#[cfg(feature = "wgpu")]
struct CompiledPipelinePlan {
    plan: RenderPlan,
    input: TextureId,
    output: TextureId,
    output_desc: TextureDesc,
}

#[cfg(feature = "wgpu")]
struct PendingHighLevelFrame {
    width: u32,
    height: u32,
    color: ColorMetadata,
    submission: WgpuSubmission,
    readback: ReadbackTicket,
}

#[cfg(feature = "wgpu")]
impl WgpuProcessor {
    /// Creates a processor with a new headless wgpu backend.
    pub fn new() -> Result<Self, WgpuBackendError> {
        let backend = WgpuBackend::new()?.with_max_in_flight(HIGH_LEVEL_IN_FLIGHT)?;
        Ok(Self::with_backend(backend))
    }

    /// Wraps an already configured wgpu backend.
    pub const fn with_backend(backend: WgpuBackend) -> Self {
        let batch_capacity = backend.max_in_flight();
        Self {
            executor: Executor::new(backend),
            compiled_plan: None,
            pending: VecDeque::new(),
            batch_capacity,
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

    fn build_plan(
        &mut self,
        descriptor: TextureDesc,
        expected: usize,
        effects: &mut EffectChain,
    ) -> Result<CompiledPipelinePlan, PipelineError> {
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(descriptor)?;
        graph.add_upload(input, vec![0; expected])?;
        let output = effects.build(&mut graph, input)?;
        let mut plan = graph.finish()?;
        plan.fuse_pointwise();
        let output_desc = plan
            .textures()
            .iter()
            .find(|resource| resource.id == output)
            .map(|resource| resource.desc)
            .ok_or(GraphError::UnknownTexture { texture: output })?;
        Ok(CompiledPipelinePlan {
            plan,
            input,
            output,
            output_desc,
        })
    }

    fn invalidate_compiled_plan(&mut self) {
        self.compiled_plan = None;
    }

    fn process_frames<I>(
        &mut self,
        frames: I,
        effects: &mut EffectChain,
    ) -> Result<Vec<ImageBuffer>, PipelineError>
    where
        I: IntoIterator<Item = ImageBuffer>,
    {
        if effects.temporal_requirements() != TemporalRequirements::default() {
            return frames
                .into_iter()
                .map(|frame| self.process_one(frame, effects))
                .collect();
        }

        let mut outputs = Vec::new();
        for frame in frames {
            self.submit_frame(frame, effects)?;
            if self.pending.len() >= self.batch_capacity {
                outputs.push(self.poll_completed_frame()?);
            }
        }
        while !self.pending.is_empty() {
            outputs.push(self.poll_completed_frame()?);
        }
        Ok(outputs)
    }

    fn process_one(
        &mut self,
        input: ImageBuffer,
        effects: &mut EffectChain,
    ) -> Result<ImageBuffer, PipelineError> {
        self.submit_frame(input, effects)?;
        self.poll_completed_frame()
    }

    fn submit_frame(
        &mut self,
        input: ImageBuffer,
        effects: &mut EffectChain,
    ) -> Result<(), PipelineError> {
        input.validate()?;
        if input.pixel_format != PixelFormat::Rgba8 {
            return Err(PipelineError::UnsupportedInputFormat(input.pixel_format));
        }
        let descriptor = input.as_frame_desc();
        let width = input.width;
        let height = input.height;
        let color = input.color;
        let pixels = input.pixels;
        let expected = pixels.len();
        let reusable = effects.temporal_requirements() == TemporalRequirements::default();
        let cached_descriptor = self
            .compiled_plan
            .as_ref()
            .and_then(|compiled| compiled.plan.textures().first())
            .map(|resource| resource.desc);
        let cached_matches = reusable && cached_descriptor == Some(descriptor.image);
        let mut compiled = if cached_matches {
            self.compiled_plan
                .take()
                .expect("cached plan exists after cache check")
        } else {
            self.build_plan(descriptor.image, expected, effects)?
        };
        compiled.plan.replace_upload(compiled.input, pixels)?;
        let (submission, readback) = self.executor.backend_mut().execute_with_readback(
            &descriptor,
            &compiled.plan,
            compiled.output,
            compiled.output_desc.extent.width,
            compiled.output_desc.extent.height,
        )?;
        if reusable {
            self.compiled_plan = Some(compiled);
        }
        self.pending.push_back(PendingHighLevelFrame {
            width,
            height,
            color,
            submission,
            readback,
        });
        Ok(())
    }

    fn poll_completed_frame(&mut self) -> Result<ImageBuffer, PipelineError> {
        let front = self.pending.front_mut().expect("a frame is pending");
        let pixels = loop {
            if let Some(pixels) = self
                .executor
                .backend_mut()
                .poll_readback(&mut front.readback)?
            {
                break pixels;
            }
            std::thread::yield_now();
        };
        while self.executor.poll_submission(&mut front.submission)? == SubmissionStatus::Pending {
            std::thread::yield_now();
        }
        let completed = self.pending.pop_front().expect("front exists");
        ImageBuffer::rgba8(completed.width, completed.height, pixels, completed.color)
            .map_err(Into::into)
    }
}

#[cfg(feature = "wgpu")]
impl FrameProcessor for WgpuProcessor {
    type Error = PipelineError;

    fn process(
        &mut self,
        input: ImageBuffer,
        effects: &mut crate::effects::EffectChain,
    ) -> Result<ImageBuffer, Self::Error> {
        self.process_one(input, effects)
    }

    fn process_frames<I>(
        &mut self,
        frames: I,
        effects: &mut crate::effects::EffectChain,
    ) -> Result<Vec<ImageBuffer>, Self::Error>
    where
        I: IntoIterator<Item = ImageBuffer>,
    {
        self.process_frames(frames, effects)
    }

    fn invalidate_cache(&mut self) {
        self.invalidate_compiled_plan();
    }
}

#[cfg(test)]
mod generic_tests {
    use std::convert::Infallible;

    use motionforge_core::{AlphaMode, ColorMetadata, ColorSpace};
    use motionforge_fx::EffectChain;

    use super::*;

    struct PassthroughProcessor;

    impl FrameProcessor for PassthroughProcessor {
        type Error = Infallible;

        fn process(
            &mut self,
            input: ImageBuffer,
            _effects: &mut crate::effects::EffectChain,
        ) -> Result<ImageBuffer, Self::Error> {
            Ok(input)
        }
    }

    fn fixture(value: u8) -> ImageBuffer {
        ImageBuffer::rgba8(
            1,
            1,
            vec![value, value, value, 255],
            ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
        )
        .unwrap()
    }

    #[test]
    fn custom_processors_use_the_backend_neutral_pipeline_contract() {
        let mut pipeline = Pipeline::new(PassthroughProcessor);
        pipeline = pipeline.with_effects(EffectChain::new());

        let outputs = pipeline
            .process_frames([fixture(1), fixture(2), fixture(3)])
            .unwrap();

        assert_eq!(outputs.len(), 3);
        assert_eq!(outputs[0].pixels[0], 1);
        assert_eq!(outputs[2].pixels[0], 3);
    }
}

#[cfg(all(test, feature = "wgpu"))]
mod tests {
    use std::convert::Infallible;

    use motionforge_algorithms::{EXPOSURE_WGSL, GAMMA_WGSL, GaussianBlur};
    use motionforge_core::TextureUsage;
    use motionforge_fx::{EffectChain, GaussianBlurEffect, ShaderEffect};

    use super::*;

    struct InvalidationProbe {
        invalidations: usize,
    }

    impl FrameProcessor for InvalidationProbe {
        type Error = Infallible;

        fn process(
            &mut self,
            input: ImageBuffer,
            _effects: &mut EffectChain,
        ) -> Result<ImageBuffer, Self::Error> {
            Ok(input)
        }

        fn invalidate_cache(&mut self) {
            self.invalidations += 1;
        }
    }

    #[test]
    fn pipeline_configuration_invalidates_processor_cache() {
        let mut pipeline = Pipeline::new(InvalidationProbe { invalidations: 0 });

        pipeline.push(GaussianBlurEffect::new(GaussianBlur::new(1, 1.0).unwrap()));
        assert_eq!(pipeline.processor().invalidations, 1);

        pipeline.reset();
        assert_eq!(pipeline.processor().invalidations, 2);

        let pipeline = pipeline.with_effects(EffectChain::new());
        assert_eq!(pipeline.processor().invalidations, 3);
    }

    #[test]
    fn wgpu_processor_builds_the_fused_variant_for_supported_pointwise_effects() {
        let mut processor = WgpuProcessor::new().unwrap();
        let mut effects = EffectChain::new();
        effects.push(
            ShaderEffect::new("motionforge.exposure", EXPOSURE_WGSL).with_parameters(vec![0; 16]),
        );
        effects
            .push(ShaderEffect::new("motionforge.gamma", GAMMA_WGSL).with_parameters(vec![0; 16]));

        let plan = processor
            .build_plan(
                TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED | TextureUsage::COPY_DST),
                4,
                &mut effects,
            )
            .unwrap()
            .plan;

        assert_eq!(plan.passes().len(), 2);
        assert!(plan
            .passes()
            .iter()
            .any(|pass| matches!(pass, motionforge_gpu::Pass::Compute(compute) if compute.shader.as_str() == "motionforge.fused.exposure-gamma")));
    }
}
