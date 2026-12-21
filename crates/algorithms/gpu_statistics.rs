use fluxen_core::{
    BufferDesc, BufferUsage, Extent, PixelFormat, ResourceDimension, TextureDesc, TextureUsage,
};
use fluxen_gpu::{
    Access, BufferBinding, BufferComputePass, GraphError, MixedComputePass, RenderGraph,
    RenderPlan, ShaderId, TextureId,
};

/// The stages used by the RGBA8 statistics pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StatisticsStage {
    /// Clears the 256 histogram counters.
    ClearHistogram,
    /// Accumulates one histogram contribution per input pixel.
    BuildHistogram,
    /// Reduces partial counters into the final histogram.
    ReduceHistogram,
    /// Builds a monotonic 8-bit transfer LUT from the histogram.
    BuildLut,
    /// Applies the transfer LUT to the source image.
    ApplyLut,
}

impl StatisticsStage {
    /// All stages in execution order.
    pub const ALL: [Self; 5] = [
        Self::ClearHistogram,
        Self::BuildHistogram,
        Self::ReduceHistogram,
        Self::BuildLut,
        Self::ApplyLut,
    ];

    /// Returns the checked-in WGSL source for this stage.
    pub const fn shader_source(self) -> &'static str {
        match self {
            Self::ClearHistogram => GPU_STATISTICS_CLEAR_HISTOGRAM_WGSL,
            Self::BuildHistogram => GPU_STATISTICS_BUILD_HISTOGRAM_WGSL,
            Self::ReduceHistogram => GPU_STATISTICS_REDUCE_HISTOGRAM_WGSL,
            Self::BuildLut => GPU_STATISTICS_BUILD_LUT_WGSL,
            Self::ApplyLut => GPU_STATISTICS_APPLY_LUT_WGSL,
        }
    }
}

/// A logical storage resource declared by a statistics plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatisticsResource {
    /// The source RGBA8 image.
    InputImage,
    /// The destination RGBA8 image for LUT application.
    OutputImage,
    /// The 256-bin atomic accumulation buffer.
    Histogram,
    /// The compact partial histogram buffer.
    Partials,
    /// The 256-entry transfer LUT.
    Lut,
}

/// A backend-neutral dispatch declaration for one statistics stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StatisticsDispatch {
    stage: StatisticsStage,
    workgroups: [u32; 3],
    resources: Vec<StatisticsResource>,
}

impl StatisticsDispatch {
    /// Returns the algorithm stage represented by this dispatch.
    pub const fn stage(&self) -> StatisticsStage {
        self.stage
    }

    /// Returns the dispatch workgroup dimensions.
    pub const fn workgroups(&self) -> [u32; 3] {
        self.workgroups
    }

    /// Returns the logical resources bound by this dispatch.
    pub fn resources(&self) -> &[StatisticsResource] {
        &self.resources
    }
}

/// Parameters shared by the RGBA8 histogram and LUT stages.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StatisticsGpuParameters {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Number of histogram bins.
    pub bins: u32,
    /// Lower percentile used by auto-levels.
    pub low_percentile: f32,
    /// Upper percentile used by auto-levels.
    pub high_percentile: f32,
}

/// Configuration for GPU equalization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EqualizationConfig;

/// Configuration for percentile-based GPU auto-levels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutoLevelsGpuConfig {
    /// Inclusive lower percentile in `[0, 1]`.
    pub low_percentile: f32,
    /// Inclusive upper percentile in `[0, 1]`.
    pub high_percentile: f32,
}

impl AutoLevelsGpuConfig {
    /// Creates a validated percentile configuration.
    pub fn new(low_percentile: f32, high_percentile: f32) -> Result<Self, StatisticsGpuError> {
        if !low_percentile.is_finite()
            || !high_percentile.is_finite()
            || !(0.0..=1.0).contains(&low_percentile)
            || !(0.0..=1.0).contains(&high_percentile)
            || low_percentile >= high_percentile
        {
            return Err(StatisticsGpuError::InvalidPercentiles {
                low: low_percentile,
                high: high_percentile,
            });
        }
        Ok(Self {
            low_percentile,
            high_percentile,
        })
    }
}

/// Errors returned while building a GPU statistics plan.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StatisticsGpuError {
    /// The first GPU statistics implementation is exact for RGBA8 only.
    UnsupportedFormat {
        /// Pixel format of the input texture.
        format: PixelFormat,
    },
    /// The image extent is zero or cannot be represented by the dispatch contract.
    InvalidExtent,
    /// Percentiles are not finite, ordered, or inside `[0, 1]`.
    InvalidPercentiles {
        /// Lower percentile supplied to the operation.
        low: f32,
        /// Upper percentile supplied to the operation.
        high: f32,
    },
}

impl std::fmt::Display for StatisticsGpuError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedFormat { format } => {
                write!(formatter, "GPU statistics require RGBA8, got {format:?}")
            }
            Self::InvalidExtent => {
                formatter.write_str("GPU statistics require a non-zero 2D extent")
            }
            Self::InvalidPercentiles { low, high } => {
                write!(
                    formatter,
                    "invalid GPU auto-level percentiles {low}..{high}"
                )
            }
        }
    }
}

impl std::error::Error for StatisticsGpuError {}

/// Errors raised while attaching a GPU statistics operation to an existing graph.
#[derive(Debug, PartialEq)]
pub enum StatisticsGraphError {
    /// The graph operation failed validation or could not be recorded.
    Graph(GraphError),
    /// The graph input is not a 2D texture.
    UnsupportedInputDimension {
        /// Resource dimension of the supplied input.
        actual: ResourceDimension,
    },
    /// The graph input descriptor cannot produce a GPU statistics plan.
    Plan(StatisticsGpuError),
    /// The graph input does not match the validated operation extent.
    InputExtentMismatch {
        /// Extent required by the validated plan.
        expected: Extent,
        /// Extent of the supplied input.
        actual: Extent,
    },
    /// The graph input does not match the validated operation format.
    InputFormatMismatch {
        /// Pixel format required by the validated plan.
        expected: PixelFormat,
        /// Pixel format of the supplied input.
        actual: PixelFormat,
    },
}

impl std::fmt::Display for StatisticsGraphError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Graph(error) => error.fmt(formatter),
            Self::UnsupportedInputDimension { actual } => {
                write!(
                    formatter,
                    "GPU statistics require a 2D input, got {actual:?}"
                )
            }
            Self::Plan(error) => error.fmt(formatter),
            Self::InputExtentMismatch { expected, actual } => {
                write!(
                    formatter,
                    "GPU statistics require extent {expected:?}, got {actual:?}"
                )
            }
            Self::InputFormatMismatch { expected, actual } => {
                write!(
                    formatter,
                    "GPU statistics require format {expected:?}, got {actual:?}"
                )
            }
        }
    }
}

impl std::error::Error for StatisticsGraphError {}

impl From<GraphError> for StatisticsGraphError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
}

/// Buffer resources produced by a graph-local GPU histogram operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuHistogramGraphOutput {
    /// Final 256-bin brightness histogram.
    pub histogram: fluxen_gpu::BufferId,
    /// Per-workgroup partial histogram consumed by the reduction pass.
    pub partials: fluxen_gpu::BufferId,
}

/// Resources produced by a graph-local GPU equalization operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuEqualizationGraphOutput {
    /// Equalized RGBA8 image.
    pub image: TextureId,
    /// Final 256-bin brightness histogram.
    pub histogram: fluxen_gpu::BufferId,
    /// Per-workgroup partial histogram.
    pub partials: fluxen_gpu::BufferId,
    /// Transfer LUT applied to the output image.
    pub lut: fluxen_gpu::BufferId,
}

/// A complete backend-neutral GPU statistics plan.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuStatisticsPlan {
    extent: Extent,
    format: PixelFormat,
    parameters: StatisticsGpuParameters,
    dispatches: Vec<StatisticsDispatch>,
}

impl GpuStatisticsPlan {
    /// Returns the source image extent.
    pub const fn extent(&self) -> Extent {
        self.extent
    }

    /// Returns the exact input format accepted by this plan.
    pub const fn format(&self) -> PixelFormat {
        self.format
    }

    /// Returns the stages in execution order.
    pub fn stages(&self) -> Vec<StatisticsStage> {
        self.dispatches
            .iter()
            .map(|dispatch| dispatch.stage)
            .collect()
    }

    /// Returns all dispatch declarations in execution order.
    pub fn dispatches(&self) -> &[StatisticsDispatch] {
        &self.dispatches
    }

    /// Returns the scalar parameters shared by the pipeline.
    pub const fn parameters(&self) -> StatisticsGpuParameters {
        self.parameters
    }

    /// Returns the WGSL source associated with a stage.
    pub const fn shader_source(&self, stage: StatisticsStage) -> &'static str {
        stage.shader_source()
    }

    /// Adds the histogram and reduction stages to an existing graph.
    pub fn add_histogram_to_graph(
        &self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<GpuHistogramGraphOutput, StatisticsGraphError> {
        self.validate_graph_input(graph, input)?;
        if self.dispatches.len() < 3 {
            return Err(StatisticsGraphError::Graph(GraphError::InvalidDescriptor(
                fluxen_core::DescriptorError::ZeroBufferSize,
            )));
        }
        let (histogram, partials, _groups) = self.add_histogram_passes(graph, input)?;
        Ok(GpuHistogramGraphOutput {
            histogram,
            partials,
        })
    }

    /// Adds the complete RGBA8 equalization pipeline to an existing graph.
    pub fn add_equalization_to_graph(
        &self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<GpuEqualizationGraphOutput, StatisticsGraphError> {
        self.add_lut_pipeline_to_graph(
            graph,
            input,
            "motionforge.statistics.equalization-lut",
            GPU_STATISTICS_BUILD_EQUALIZATION_LUT_WGSL,
            "build equalization LUT",
            Vec::new(),
        )
    }

    /// Adds the complete percentile-based auto-levels pipeline to an existing graph.
    pub fn add_auto_levels_to_graph(
        &self,
        graph: &mut RenderGraph,

        input: TextureId,
    ) -> Result<GpuEqualizationGraphOutput, StatisticsGraphError> {
        self.add_lut_pipeline_to_graph(
            graph,
            input,
            "motionforge.statistics.auto-levels-lut",
            GPU_STATISTICS_BUILD_LUT_WGSL,
            "build auto-levels LUT",
            [
                self.parameters.low_percentile.to_ne_bytes(),
                self.parameters.high_percentile.to_ne_bytes(),
                [0; 4],
                [0; 4],
            ]
            .into_iter()
            .flatten()
            .collect(),
        )
    }

    fn add_lut_pipeline_to_graph(
        &self,
        graph: &mut RenderGraph,
        input: TextureId,
        lut_label: &'static str,
        lut_shader_source: &'static str,
        lut_pass_label: &'static str,
        lut_parameters: Vec<u8>,
    ) -> Result<GpuEqualizationGraphOutput, StatisticsGraphError> {
        self.validate_graph_input(graph, input)?;
        if self.dispatches.len() != StatisticsStage::ALL.len() {
            return Err(StatisticsGraphError::Graph(GraphError::InvalidDescriptor(
                fluxen_core::DescriptorError::ZeroBufferSize,
            )));
        }
        let (histogram, partials, groups) = self.add_histogram_passes(graph, input)?;
        let lut = graph.create_buffer(BufferDesc::new(
            256 * 4,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))?;
        let lut_shader = ShaderId::new(lut_label);
        graph.register_wgsl(lut_shader.clone(), lut_shader_source)?;
        graph.add_mixed_compute_pass(MixedComputePass {
            label: lut_pass_label.into(),
            shader: lut_shader,
            reads: Vec::new(),
            writes: Vec::new(),
            buffer_bindings: vec![
                BufferBinding::storage(0, histogram, Access::Read),
                BufferBinding::storage(1, lut, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: lut_parameters,
            buffer_reads: vec![histogram],
            buffer_writes: vec![lut],
        })?;
        let output = graph.create_texture(TextureDesc::rgba8_2d(
            self.extent.width,
            self.extent.height,
            TextureUsage::STORAGE | TextureUsage::COPY_SRC,
        ))?;
        let apply_shader = ShaderId::new("motionforge.statistics.apply-lut");
        graph.register_wgsl(apply_shader.clone(), GPU_STATISTICS_APPLY_LUT_WGSL)?;
        graph.add_mixed_compute_pass(MixedComputePass {
            label: "apply equalization LUT".into(),
            shader: apply_shader,
            reads: vec![input],
            writes: vec![output],
            buffer_bindings: vec![BufferBinding::storage(2, lut, Access::Read)],
            buffer_reads: vec![lut],
            buffer_writes: Vec::new(),
            workgroups: groups,
            parameters: Vec::new(),
        })?;
        Ok(GpuEqualizationGraphOutput {
            image: output,
            histogram,
            partials,
            lut,
        })
    }

    fn validate_graph_input(
        &self,
        graph: &RenderGraph,
        input: TextureId,
    ) -> Result<(), StatisticsGraphError> {
        let descriptor = graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        if descriptor.extent != self.extent {
            return Err(StatisticsGraphError::InputExtentMismatch {
                expected: self.extent,
                actual: descriptor.extent,
            });
        }
        if descriptor.format != self.format {
            return Err(StatisticsGraphError::InputFormatMismatch {
                expected: self.format,
                actual: descriptor.format,
            });
        }
        Ok(())
    }

    fn add_histogram_passes(
        &self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<(fluxen_gpu::BufferId, fluxen_gpu::BufferId, [u32; 3]), GraphError> {
        let groups = [
            self.extent.width.div_ceil(16),
            self.extent.height.div_ceil(16),
            1,
        ];
        let partial_bytes = u64::from(groups[0])
            .checked_mul(u64::from(groups[1]))
            .and_then(|groups| groups.checked_mul(256 * 4))
            .ok_or(GraphError::InvalidDescriptor(
                fluxen_core::DescriptorError::ZeroBufferSize,
            ))?;
        let histogram = graph.create_buffer(BufferDesc::new(
            256 * 4,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))?;
        let partials = graph.create_buffer(BufferDesc::storage(partial_bytes))?;
        let clear_shader = ShaderId::new("motionforge.statistics.clear");
        graph.register_wgsl(clear_shader.clone(), GPU_STATISTICS_CLEAR_HISTOGRAM_WGSL)?;
        graph.add_buffer_compute_pass(BufferComputePass {
            label: "clear statistics buffers".into(),
            shader: clear_shader,
            reads: Vec::new(),
            writes: vec![histogram, partials],
            bindings: vec![
                BufferBinding::storage(0, histogram, Access::Write),
                BufferBinding::storage(1, partials, Access::Write),
            ],
            workgroups: [groups[0] * groups[1], 1, 1],
            parameters: Vec::new(),
        })?;
        let histogram_shader = ShaderId::new("motionforge.statistics.build-histogram");
        graph.register_wgsl(
            histogram_shader.clone(),
            GPU_STATISTICS_BUILD_HISTOGRAM_WGSL,
        )?;
        graph.add_mixed_compute_pass(MixedComputePass {
            label: "build statistics histogram".into(),
            shader: histogram_shader,
            reads: vec![input],
            writes: Vec::new(),
            buffer_bindings: vec![BufferBinding::storage(1, partials, Access::ReadWrite)],
            buffer_reads: vec![partials],
            buffer_writes: vec![partials],
            workgroups: groups,
            parameters: Vec::new(),
        })?;
        let reduce_shader = ShaderId::new("motionforge.statistics.reduce");
        graph.register_wgsl(reduce_shader.clone(), GPU_STATISTICS_REDUCE_HISTOGRAM_WGSL)?;
        graph.add_buffer_compute_pass(BufferComputePass {
            label: "reduce statistics histogram".into(),
            shader: reduce_shader,
            reads: vec![partials],
            writes: vec![histogram],
            bindings: vec![
                BufferBinding::storage(0, partials, Access::Read),
                BufferBinding::storage(1, histogram, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })?;
        Ok((histogram, partials, groups))
    }

    /// Builds an executable RGBA8 equalization graph with no CPU round-trip between stages.
    ///
    /// The returned output texture is the logical result resource. The graph owns the input
    /// upload and all intermediate histogram/partial/LUT buffers, so a backend can encode the
    /// complete pipeline in one command encoder and one submission.
    pub fn into_equalization_graph(
        self,
        input: Vec<u8>,
    ) -> Result<(RenderPlan, TextureId), GraphError> {
        let extent = self.extent;
        let usage = TextureUsage::SAMPLED | TextureUsage::COPY_DST;
        let output_usage = TextureUsage::STORAGE | TextureUsage::COPY_SRC;
        let mut graph = RenderGraph::new();
        let input_texture =
            graph.create_texture(TextureDesc::rgba8_2d(extent.width, extent.height, usage))?;
        let output_texture = graph.create_texture(TextureDesc::rgba8_2d(
            extent.width,
            extent.height,
            output_usage,
        ))?;
        let expected = extent
            .element_count()
            .and_then(|count| count.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
            .ok_or(GraphError::UploadTooLarge {
                texture: input_texture,
            })?;
        if input.len() != expected {
            return Err(GraphError::UploadLength {
                texture: input_texture,
                expected,
                actual: input.len(),
            });
        }
        let groups = [extent.width.div_ceil(16), extent.height.div_ceil(16), 1];
        let partial_bytes = u64::from(groups[0])
            .checked_mul(u64::from(groups[1]))
            .and_then(|groups| groups.checked_mul(256 * 4))
            .ok_or(GraphError::InvalidDescriptor(
                fluxen_core::DescriptorError::ZeroBufferSize,
            ))?;
        let histogram = graph.create_buffer(BufferDesc::storage(256 * 4))?;
        let partials = graph.create_buffer(BufferDesc::storage(partial_bytes))?;
        let lut = graph.create_buffer(BufferDesc::storage(256 * 4))?;
        graph.add_upload(input_texture, input)?;
        let clear_shader = ShaderId::new("motionforge.statistics.clear");
        graph.register_wgsl(clear_shader.clone(), GPU_STATISTICS_CLEAR_HISTOGRAM_WGSL)?;
        graph.add_buffer_compute_pass(BufferComputePass {
            label: "clear statistics buffers".into(),
            shader: clear_shader,
            reads: Vec::new(),
            writes: vec![histogram, partials],
            bindings: vec![
                BufferBinding::storage(0, histogram, Access::Write),
                BufferBinding::storage(1, partials, Access::Write),
            ],
            workgroups: [256, 1, 1],
            parameters: Vec::new(),
        })?;
        let histogram_shader = ShaderId::new("motionforge.statistics.build-histogram");
        graph.register_wgsl(
            histogram_shader.clone(),
            GPU_STATISTICS_BUILD_HISTOGRAM_WGSL,
        )?;
        graph.add_mixed_compute_pass(MixedComputePass {
            label: "build statistics histogram".into(),
            shader: histogram_shader,
            reads: vec![input_texture],
            writes: Vec::new(),
            buffer_bindings: vec![BufferBinding::storage(1, partials, Access::ReadWrite)],
            buffer_reads: vec![partials],
            buffer_writes: vec![partials],
            workgroups: groups,
            parameters: Vec::new(),
        })?;
        let reduce_shader = ShaderId::new("motionforge.statistics.reduce");
        graph.register_wgsl(reduce_shader.clone(), GPU_STATISTICS_REDUCE_HISTOGRAM_WGSL)?;
        graph.add_buffer_compute_pass(BufferComputePass {
            label: "reduce statistics histogram".into(),
            shader: reduce_shader,
            reads: vec![partials],
            writes: vec![histogram],
            bindings: vec![
                BufferBinding::storage(0, partials, Access::Read),
                BufferBinding::storage(1, histogram, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })?;
        let lut_shader = ShaderId::new("motionforge.statistics.equalization-lut");
        graph.register_wgsl(
            lut_shader.clone(),
            GPU_STATISTICS_BUILD_EQUALIZATION_LUT_WGSL,
        )?;
        graph.add_buffer_compute_pass(BufferComputePass {
            label: "build equalization LUT".into(),
            shader: lut_shader,
            reads: vec![histogram],
            writes: vec![lut],
            bindings: vec![
                BufferBinding::storage(0, histogram, Access::Read),
                BufferBinding::storage(1, lut, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })?;
        let apply_shader = ShaderId::new("motionforge.statistics.apply-lut");
        graph.register_wgsl(apply_shader.clone(), GPU_STATISTICS_APPLY_LUT_WGSL)?;
        graph.add_mixed_compute_pass(MixedComputePass {
            label: "apply equalization LUT".into(),
            shader: apply_shader,
            reads: vec![input_texture],
            writes: vec![output_texture],
            buffer_bindings: vec![BufferBinding::storage(2, lut, Access::Read)],
            buffer_reads: vec![lut],
            buffer_writes: Vec::new(),
            workgroups: groups,
            parameters: Vec::new(),
        })?;
        Ok((graph.finish()?, output_texture))
    }
}

/// Builds exact RGBA8 histogram, LUT, equalization, and auto-levels plans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuStatisticsGraphBuilder {
    extent: Extent,
    format: PixelFormat,
}

impl GpuStatisticsGraphBuilder {
    /// Creates a builder for an image descriptor.
    pub const fn new(extent: Extent, format: PixelFormat) -> Self {
        Self { extent, format }
    }

    /// Builds the histogram and reduction stages without a transfer pass.
    pub fn build_histogram(self) -> Result<GpuStatisticsPlan, StatisticsGpuError> {
        self.build_plan(0.0, 1.0, 3)
    }

    /// Builds histogram, reduction, and LUT stages for a caller-provided LUT consumer.
    pub fn build_lut(self) -> Result<GpuStatisticsPlan, StatisticsGpuError> {
        self.build_plan(0.0, 1.0, 4)
    }

    /// Builds a histogram equalization pipeline.
    pub fn build_equalization(
        self,
        config: EqualizationConfig,
    ) -> Result<GpuStatisticsPlan, StatisticsGpuError> {
        let _ = config;
        self.build_plan(0.0, 1.0, 5)
    }

    /// Builds a percentile auto-levels pipeline.
    pub fn build_auto_levels(
        self,
        config: AutoLevelsGpuConfig,
    ) -> Result<GpuStatisticsPlan, StatisticsGpuError> {
        self.build_plan(config.low_percentile, config.high_percentile, 5)
    }

    fn build_plan(
        self,
        low_percentile: f32,
        high_percentile: f32,
        stage_count: usize,
    ) -> Result<GpuStatisticsPlan, StatisticsGpuError> {
        if self.format != PixelFormat::Rgba8 {
            return Err(StatisticsGpuError::UnsupportedFormat {
                format: self.format,
            });
        }
        if self.extent.width == 0 || self.extent.height == 0 || self.extent.depth != 1 {
            return Err(StatisticsGpuError::InvalidExtent);
        }
        let workgroups = [
            self.extent.width.div_ceil(16),
            self.extent.height.div_ceil(16),
            1,
        ];
        let stages = &StatisticsStage::ALL[..stage_count];
        let resources = [
            vec![StatisticsResource::Histogram, StatisticsResource::Partials],
            vec![StatisticsResource::InputImage, StatisticsResource::Partials],
            vec![StatisticsResource::Partials, StatisticsResource::Histogram],
            vec![StatisticsResource::Histogram, StatisticsResource::Lut],
            vec![
                StatisticsResource::InputImage,
                StatisticsResource::OutputImage,
                StatisticsResource::Lut,
            ],
        ];
        let dispatches = stages
            .iter()
            .enumerate()
            .map(|(index, stage)| StatisticsDispatch {
                stage: *stage,
                workgroups: match stage {
                    StatisticsStage::ClearHistogram => [workgroups[0] * workgroups[1], 1, 1],
                    StatisticsStage::BuildHistogram | StatisticsStage::ApplyLut => workgroups,
                    StatisticsStage::ReduceHistogram | StatisticsStage::BuildLut => [1, 1, 1],
                },
                resources: resources[index].clone(),
            })
            .collect();
        Ok(GpuStatisticsPlan {
            extent: self.extent,
            format: self.format,
            parameters: StatisticsGpuParameters {
                width: self.extent.width,
                height: self.extent.height,
                bins: 256,
                low_percentile,
                high_percentile,
            },
            dispatches,
        })
    }
}

/// WGSL stage that initializes partial histogram storage before accumulation.
pub const GPU_STATISTICS_CLEAR_HISTOGRAM_WGSL: &str =
    include_str!("shaders/gpu_statistics_clear_histogram.wgsl");
/// WGSL stage that accumulates partial histogram bins from image samples.
pub const GPU_STATISTICS_BUILD_HISTOGRAM_WGSL: &str =
    include_str!("shaders/gpu_statistics_build_histogram.wgsl");
/// WGSL stage that reduces partial histogram bins into the final histogram.
pub const GPU_STATISTICS_REDUCE_HISTOGRAM_WGSL: &str =
    include_str!("shaders/gpu_statistics_reduce_histogram.wgsl");
/// WGSL stage that builds an auto-levels lookup table from a histogram.
pub const GPU_STATISTICS_BUILD_LUT_WGSL: &str =
    include_str!("shaders/gpu_statistics_build_lut.wgsl");
/// WGSL stage that applies the generated lookup table to an image.
pub const GPU_STATISTICS_APPLY_LUT_WGSL: &str =
    include_str!("shaders/gpu_statistics_apply_lut.wgsl");
/// WGSL stage that derives an equalization lookup table from a histogram.
pub const GPU_STATISTICS_BUILD_EQUALIZATION_LUT_WGSL: &str =
    include_str!("shaders/gpu_statistics_build_equalization_lut.wgsl");
