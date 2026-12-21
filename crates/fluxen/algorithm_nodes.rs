//! Facade graph adapters for algorithms that already own neutral graph builders.
//!
//! These adapters deliberately contain no shader or dispatch implementation. They only carry
//! graph-local inputs and delegate attachment to the corresponding algorithm or effect builder.

use fluxen_algorithms::{
    AffineWarp, AutoLevelsGpuConfig, BinaryMorphologyConfig, ClassicError, ColorEffectError,
    DenseOpticalFlow, EqualizationConfig, Fft2d, FftError, FlareSourceSet, FocusStack,
    FocusStackGraphError, GaussianBlur, GpuObjectContourEdges, GpuStatisticsGraphBuilder,
    GpuStatisticsPlan, GpuWatershedConfig, LuminanceSourceExtraction, MAX_OBJECT_GRAPH_ITERATIONS,
    MorphologyChannelPolicy, MorphologyRadius, MorphologyTransform, MotionError, ObjectMaskChannel,
    PanoramaCanvas, PanoramaError, PanoramaRegistration, PhaseCorrelation,
    RegisteredPanoramaSequenceOutput, ResizeFilter, RollingShutterCorrection, Sharpen,
    SimilarityRegistration, SimilarityRegistrationConfig, SimilarityRegistrationError,
    SimilarityTransform, SourceConfidenceReduction, StabilizationTransform, StatisticsGpuError,
    StatisticsGraphError, TrackingError,
    add_object_components_pointer_jump_until_converged_to_graph,
    add_object_components_until_converged_to_graph, add_object_distance_to_graph,
    add_object_input_mask_to_graph, add_object_label_contour_edges_to_graph,
    add_object_marker_fallback_to_graph, add_object_peaks_from_blurred_distance_to_graph,
    add_object_watershed_to_graph_until_converged, resize_rgba8,
};
pub use fluxen_algorithms::{GpuEqualizationGraphOutput, GpuHistogramGraphOutput, WatershedOutput};
use fluxen_fx::{EffectError, TemporalBlendEffect, TemporalDenoiseEffect};
use fluxen_gpu::BufferId;
use fluxen_gpu::{GraphError, GraphNode, RenderGraph, TextureId};

use fluxen_core::{
    BufferError, ColorMetadata, Extent, ImageBuffer, PixelFormat, ResourceDimension, TextureDesc,
    TextureUsage,
};
use std::{
    borrow::Cow,
    time::{Duration, Instant},
};

use crate::compositing::{SharpenNode, TemporalNode};

/// Selects the input channel used to turn pixels into a foreground mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectMarkerMaskSource {
    /// Threshold Rec. 709-like encoded luminance. This preserves the previous default behavior.
    Luminance,
    /// Threshold only the encoded red channel.
    RedChannel,
}

/// Selects the structuring element used by the cleanup opening.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectMarkerCleanupShape {
    /// Rounded elliptical neighborhood. This preserves the previous default behavior.
    Ellipse,
    /// Full rectangular neighborhood.
    Rectangle,
}

/// Selects the algorithm used to label foreground components.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectMarkerComponentSolver {
    /// Use synchronous minimum-label propagation. The standalone algorithm helper remains
    /// finite-budget; `ObjectMarkerNode` continues this solver through runtime status checks.
    Synchronous,
    /// Use direct-neighbor propagation with parent-pointer jumps. Runtime status checks continue
    /// this recurrence to its proven pixel-count bound before downstream stages consume labels.
    /// Intermediate labels differ from synchronous propagation.
    PointerJumping,
    /// Use resident tiled 8-connected CCL with fixed 16×16 tiles and full-frame `O(P)` buffers.
    /// This explicit opt-in can use more graph-buffer memory than other solvers; device resource
    /// limits can reject its plan with a typed error. No automatic fallback is performed.
    ResidentTiled,
}

/// Validated settings for GPU marker-based object splitting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectMarkerConfig {
    /// Binary mask threshold in the selected input channel, in 0..=255.
    pub threshold: u8,
    /// Input channel policy for the binary mask.
    pub mask_source: ObjectMarkerMaskSource,
    /// Structuring-element shape used by the opening cleanup.
    pub cleanup_shape: ObjectMarkerCleanupShape,
    /// Connected-component labeling algorithm.
    pub component_solver: ObjectMarkerComponentSolver,
    /// Morphology radius used by the opening cleanup.
    pub cleanup_radius: u32,
    /// Local distance-maximum neighborhood radius used to seed markers.
    pub peak_radius: u32,
    /// Initial propagation chunk for foreground and marker component labeling with either solver.
    /// Runtime status checks continue until convergence within the solver's proven pixel-count
    /// bound. This value controls the first chunk, not the total round limit.
    pub component_iteration_budget: u32,
    /// Initial propagation rounds for watershed label propagation.
    ///
    /// `GraphSession` continues bounded GPU chunks while the status reports active propagation.
    pub watershed_iteration_budget: u32,
    /// Whether to declare label-separated contour records in the graph.
    pub include_contours: bool,
}

impl Default for ObjectMarkerConfig {
    fn default() -> Self {
        Self {
            threshold: 128,
            mask_source: ObjectMarkerMaskSource::Luminance,
            cleanup_shape: ObjectMarkerCleanupShape::Ellipse,
            component_solver: ObjectMarkerComponentSolver::PointerJumping,
            cleanup_radius: 1,
            peak_radius: 2,
            component_iteration_budget: 32,
            watershed_iteration_budget: 256,
            include_contours: true,
        }
    }
}

/// Graph-local outputs from marker-based object splitting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutput {
    /// Exact settings used by the graph node to declare this output.
    ///
    /// Session-owned execution modes use this value to preserve the same semantics without
    /// reinterpreting caller settings.
    pub config: ObjectMarkerConfig,
    /// Buffer containing one label per pixel followed by the watershed status word.
    pub labels_and_status: BufferId,
    /// Optional label-separated contour storage descriptor; host rings require explicit readback
    /// and [`GpuObjectContourEdges::decode`].
    pub contours: Option<GpuObjectContourEdges>,
    /// Input extent shared by labels and optional contours.
    pub extent: fluxen_core::Extent,
    /// Graph-local resources immediately before watershed propagation.
    ///
    /// Select these resources with `GraphSession::new_outputs` to execute the real foreground,
    /// component, and marker GPU stages while pruning watershed and contour suffixes.
    pub watershed_inputs: ObjectMarkerWatershedInputs,
}

/// Foreground and canonical label buffers consumed by Object Marker watershed initialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectMarkerWatershedInputs {
    /// Cleaned RGBA8 foreground texture consumed by watershed initialization.
    pub foreground: TextureId,
    /// Foreground connected-component labels followed by the runtime status word.
    pub components_and_status: BufferId,
    /// Marker connected-component labels followed by the runtime status word.
    pub markers_and_status: BufferId,
    /// Shared input extent of the foreground and label buffers.
    pub extent: fluxen_core::Extent,
}

/// A graph node that discovers pairwise overlaps and stitches captures in any input order.
pub struct PanoramaNode {
    sources: Vec<TextureId>,
    canvas: Option<PanoramaCanvas>,
    feather_width: u32,
}

impl PanoramaNode {
    /// Creates a panorama from an unordered collection of same-size captures.
    ///
    /// Pairwise translation registration, pose solving, and consistency checks are declared in
    /// the attached graph and run on the GPU. Inputs must form a connected overlap set.
    pub fn new(sources: Vec<TextureId>) -> Self {
        Self {
            sources,
            canvas: None,
            feather_width: 48,
        }
    }

    /// Selects fixed output bounds. Placements that do not fit are reported through the
    /// output's explicit placement/status readback rather than being clipped.
    pub const fn canvas(mut self, canvas: PanoramaCanvas) -> Self {
        self.canvas = Some(canvas);
        self
    }

    /// Sets the feather width in source pixels. The default is 48 pixels.
    pub const fn feather_width(mut self, feather_width: u32) -> Self {
        self.feather_width = feather_width;
        self
    }
}

/// Graph-local outputs from a registered panorama node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PanoramaNodeOutput {
    /// Stitched RGBA8 output texture.
    pub texture: TextureId,
    /// Little-endian status header and signed canvas-relative source positions.
    pub layout: BufferId,
    /// Caller-selected output extent.
    pub extent: Extent,
    /// Caller-selected world coordinate at the upper-left output pixel.
    pub origin: (i32, i32),
    /// Number of inputs in caller order.
    pub source_count: usize,
}

impl From<RegisteredPanoramaSequenceOutput> for PanoramaNodeOutput {
    fn from(output: RegisteredPanoramaSequenceOutput) -> Self {
        Self {
            texture: output.texture,
            layout: output.layout,
            extent: output.extent,
            origin: output.origin,
            source_count: output.source_count,
        }
    }
}

impl GraphNode for PanoramaNode {
    type Output = PanoramaNodeOutput;
    type Error = PanoramaError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        if self.sources.is_empty() {
            return Err(PanoramaError::EmptyInputs);
        }
        let canvas = self.canvas.ok_or(PanoramaError::MissingCanvas)?;
        let first = graph
            .texture_desc(self.sources[0])
            .ok_or(GraphError::UnknownTexture {
                texture: self.sources[0],
            })?;
        if first.dimension != fluxen_core::ResourceDimension::D2
            || first.format != PixelFormat::Rgba8
        {
            return Err(PanoramaError::UnsupportedInput);
        }
        let registration = PanoramaRegistration::new(first.extent.width, first.extent.height)?;
        registration
            .add_registered_sources_to_graph(graph, &self.sources, canvas, self.feather_width)
            .map(Into::into)
    }
}

/// Errors raised while validating or attaching an [`ObjectMarkerNode`].
#[derive(Debug)]
pub enum ObjectMarkerError {
    /// A config field is outside the supported domain.
    InvalidSetting {
        /// Name of the invalid configuration setting.
        setting: &'static str,
    },
    /// Complete contour streaming requires CCL convergence to be covered by runtime status checks.
    UnsupportedComponentSolver {
        /// Solver that cannot satisfy the streaming contract.
        solver: ObjectMarkerComponentSolver,
    },
    /// Input must use a supported two-dimensional RGBA texture format.
    UnsupportedInput,
    /// A low-level graph-native algorithm rejected its input or graph construction.
    Algorithm(fluxen_algorithms::ObjectThresholdError),
    /// Morphology lowering rejected the input graph resources.
    Morphology(fluxen_algorithms::MorphologyGraphError),
    /// Graph resource or pass construction failed.
    Graph(GraphError),
    /// The resident tiled CCL graph could not be added.
    ResidentTiled(fluxen_algorithms::ObjectComponentsTiledError),
}

impl std::fmt::Display for ObjectMarkerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidSetting { setting } => {
                write!(f, "invalid object marker setting `{setting}`")
            }
            Self::UnsupportedComponentSolver { solver } => write!(
                f,
                "object marker contour streaming does not support component solver {solver:?}"
            ),
            Self::UnsupportedInput => {
                f.write_str("object marker requires a supported 2D RGBA input")
            }
            Self::Algorithm(error) => write!(f, "object marker algorithm: {error}"),
            Self::Morphology(error) => write!(f, "object marker morphology: {error}"),
            Self::Graph(error) => write!(f, "object marker graph construction failed: {error}"),
            Self::ResidentTiled(error) => write!(f, "object marker resident tiled CCL: {error}"),
        }
    }
}

impl std::error::Error for ObjectMarkerError {}

/// GPU-resident autosplit pipeline for a binary foreground mask.
pub struct ObjectMarkerNode {
    input: TextureId,
    config: ObjectMarkerConfig,
}

impl ObjectMarkerNode {
    /// Creates a node with defaults used by the autosplit example.
    pub fn new(input: TextureId) -> Self {
        Self::with_config(input, ObjectMarkerConfig::default())
    }

    /// Creates a node with explicit autosplit settings.
    pub fn with_config(input: TextureId, config: ObjectMarkerConfig) -> Self {
        Self { input, config }
    }

    /// Creates a graph node for producing finalized labels for incremental contour extraction.
    ///
    /// This constructor disables legacy full-frame contour passes. Each component solver has a
    /// dedicated runtime status region before downstream work, so the final label status word
    /// remains dedicated to watershed convergence. The returned node only declares
    /// graph work; the caller executes it through `GraphSession` and may stream
    /// [`ObjectMarkerOutput::labels_and_status`] into contour pages.
    pub fn for_contour_stream(
        input: TextureId,
        mut config: ObjectMarkerConfig,
    ) -> Result<Self, ObjectMarkerError> {
        config.include_contours = false;
        Ok(Self { input, config })
    }
}

impl GraphNode for ObjectMarkerNode {
    type Output = ObjectMarkerOutput;
    type Error = ObjectMarkerError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        let config = self.config;
        if config.cleanup_radius == 0 || config.cleanup_radius > 250 {
            return Err(ObjectMarkerError::InvalidSetting {
                setting: "cleanup_radius",
            });
        }
        if config.peak_radius == 0 || config.peak_radius > 250 {
            return Err(ObjectMarkerError::InvalidSetting {
                setting: "peak_radius",
            });
        }
        if !(1..=MAX_OBJECT_GRAPH_ITERATIONS).contains(&config.component_iteration_budget) {
            return Err(ObjectMarkerError::InvalidSetting {
                setting: "component_iteration_budget",
            });
        }
        if !(1..=MAX_OBJECT_GRAPH_ITERATIONS).contains(&config.watershed_iteration_budget) {
            return Err(ObjectMarkerError::InvalidSetting {
                setting: "watershed_iteration_budget",
            });
        }
        let desc = graph.texture_desc(self.input).ok_or({
            ObjectMarkerError::Graph(GraphError::UnknownTexture {
                texture: self.input,
            })
        })?;
        if desc.dimension != fluxen_core::ResourceDimension::D2 {
            return Err(ObjectMarkerError::UnsupportedInput);
        }
        let thresholded_input = add_object_input_mask_to_graph(
            graph,
            self.input,
            config.threshold,
            match config.mask_source {
                ObjectMarkerMaskSource::Luminance => ObjectMaskChannel::Luminance,
                ObjectMarkerMaskSource::RedChannel => ObjectMaskChannel::Red,
            },
        )
        .map_err(ObjectMarkerError::Algorithm)?;
        let morphology_threshold = if desc.format == PixelFormat::Rgba8 {
            config.threshold
        } else {
            128
        };
        let mut cleanup = BinaryMorphologyConfig::new(
            morphology_threshold,
            MorphologyRadius::square(config.cleanup_radius).map_err(|_| {
                ObjectMarkerError::InvalidSetting {
                    setting: "cleanup_radius",
                }
            })?,
        );
        cleanup.channels = match config.mask_source {
            ObjectMarkerMaskSource::Luminance => MorphologyChannelPolicy::Luminance,
            ObjectMarkerMaskSource::RedChannel => MorphologyChannelPolicy::PerChannel,
        };
        let foreground = match config.cleanup_shape {
            ObjectMarkerCleanupShape::Ellipse => cleanup.add_elliptical_to_graph(
                graph,
                thresholded_input,
                MorphologyTransform::Opening,
            ),
            ObjectMarkerCleanupShape::Rectangle => cleanup.add_transform_to_graph(
                graph,
                thresholded_input,
                MorphologyTransform::Opening,
            ),
        }
        .map_err(ObjectMarkerError::Morphology)?;
        let distance = add_object_distance_to_graph(graph, foreground)
            .map_err(ObjectMarkerError::Algorithm)?;
        let smoothed = GaussianBlur::new(4, 1.0)
            .expect("fixed Gaussian configuration is valid")
            .add_to_graph(graph, distance)
            .map_err(ObjectMarkerError::Graph)?;
        let peaks = add_object_peaks_from_blurred_distance_to_graph(
            graph,
            distance,
            smoothed,
            config.peak_radius,
        )
        .map_err(ObjectMarkerError::Algorithm)?;
        let label_components = |graph: &mut RenderGraph, mask| match config.component_solver {
            ObjectMarkerComponentSolver::Synchronous => {
                add_object_components_until_converged_to_graph(
                    graph,
                    mask,
                    config.component_iteration_budget,
                )
                .map_err(ObjectMarkerError::Algorithm)
            }
            ObjectMarkerComponentSolver::PointerJumping => {
                add_object_components_pointer_jump_until_converged_to_graph(
                    graph,
                    mask,
                    config.component_iteration_budget,
                )
                .map_err(ObjectMarkerError::Algorithm)
            }
            ObjectMarkerComponentSolver::ResidentTiled => {
                fluxen_algorithms::add_object_components_tiled_to_graph(graph, mask)
                    .map(|candidate| candidate.labels_and_status)
                    .map_err(ObjectMarkerError::ResidentTiled)
            }
        };
        let components = label_components(graph, foreground)?;
        let peaks = add_object_marker_fallback_to_graph(graph, smoothed, peaks, components)
            .map_err(ObjectMarkerError::Algorithm)?;
        let markers = label_components(graph, peaks)?;
        let labels = add_object_watershed_to_graph_until_converged(
            graph,
            foreground,
            markers,
            components,
            config.watershed_iteration_budget,
        )
        .map_err(ObjectMarkerError::Algorithm)?;
        let contours = config
            .include_contours
            .then(|| add_object_label_contour_edges_to_graph(graph, foreground, labels))
            .transpose()
            .map_err(ObjectMarkerError::Algorithm)?;
        Ok(ObjectMarkerOutput {
            config,
            labels_and_status: labels,
            contours,
            extent: desc.extent,
            watershed_inputs: ObjectMarkerWatershedInputs {
                foreground,
                components_and_status: components,
                markers_and_status: markers,
                extent: desc.extent,
            },
        })
    }
}

/// Configured registered focus fusion for a set of owned RGBA8 frames.
///
/// Attachment performs CPU similarity-registration and crop control synchronously, then adds
/// uploads and GPU warp, focus-fusion, and optional post-processing passes to the graph. It never
/// submits GPU work. File decoding, graph execution, and output readback remain host operations.
pub struct MultifocusNode<'a> {
    images: Vec<Cow<'a, ImageBuffer>>,
    input_textures: Option<Vec<TextureId>>,
    maximum_iterations: usize,
    automatic_crop: bool,
    crop_inset_fraction: f32,
    focus_levels: u32,
    sharpness: f32,
    enhance_contrast: bool,
}

/// Registered output transform and confidence information for one multifocus input frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultifocusRegistration {
    /// Maps output crop coordinates to this source frame's coordinates.
    pub output_to_input: AffineWarp,
    /// Normalized registration confidence in `[0, 1]`.
    pub confidence: f32,
    /// Fraction of reference pixels that overlap this source frame.
    pub overlap_ratio: f32,
    /// Number of bounded similarity-refinement rounds used; zero for the identity frame.
    pub iterations_used: usize,
}

/// Graph-local multifocus image output and the control metadata used to produce it.
#[derive(Clone, Debug, PartialEq)]
pub struct MultifocusOutput {
    /// Fused output texture in the attached render graph.
    pub texture: TextureId,
    /// Extent of the fused output texture.
    pub extent: Extent,
    /// Color interpretation inherited from the input frames.
    pub color: ColorMetadata,
    /// Top-left coordinate of the crop in the common source coordinate system.
    pub crop_origin: [f32; 2],
    /// Safe common-crop scale before the configured inward inset is applied.
    pub safe_scale: f32,
    /// CPU proxy, registration, and crop-preparation time, excluding graph lowering and execution.
    pub preparation_duration: Duration,
    /// Cumulative output-to-input registration for each input, in input order.
    pub registrations: Vec<MultifocusRegistration>,
}

/// Errors raised while validating or attaching a [`MultifocusNode`].
#[derive(Debug)]
pub enum MultifocusError {
    /// At least two source images are required.
    InputCount {
        /// Minimum number of images required.
        minimum: usize,
        /// Number of images supplied.
        actual: usize,
    },
    /// Supplied graph textures do not correspond one-to-one with the CPU registration images.
    InputTextureCount {
        /// Number of textures required for the registration images.
        expected: usize,
        /// Number of textures supplied.
        actual: usize,
    },
    /// A supplied graph texture is not a unique sampled, single-layer RGBA8 image of the expected extent.
    InvalidInputTexture {
        /// Zero-based input index.
        index: usize,
    },
    /// Two Multifocus inputs refer to the same graph texture.
    DuplicateInputTexture {
        /// Zero-based index of the duplicate input.
        index: usize,
    },
    /// An input image's public fields do not satisfy its packed-buffer contract.
    InvalidImage {
        /// Zero-based input index.
        index: usize,
        /// Underlying packed-buffer validation error.
        source: BufferError,
    },
    /// The node currently supports packed RGBA8 input frames only.
    UnsupportedPixelFormat {
        /// Zero-based input index.
        index: usize,
        /// Unsupported input format.
        format: PixelFormat,
    },
    /// All input images must use the same pixel extent.
    MismatchedExtent {
        /// Zero-based index of the mismatched input.
        index: usize,
    },
    /// All input images must use the same color interpretation.
    MismatchedColor {
        /// Zero-based index of the mismatched input.
        index: usize,
    },
    /// Similarity registration requires source images at least 8x8.
    RegistrationExtent {
        /// Source image width in pixels.
        width: u32,
        /// Source image height in pixels.
        height: u32,
    },
    /// A fluent setting is outside its documented range.
    InvalidSetting {
        /// Name of the invalid configuration setting.
        setting: &'static str,
    },
    /// Similarity-registration bounds or refinement budget are invalid.
    RegistrationConfig(SimilarityRegistrationError),
    /// Similarity registration failed for a specific input frame.
    Registration {
        /// Zero-based index of the input frame.
        frame: usize,
        /// Underlying registration error.
        source: SimilarityRegistrationError,
    },
    /// A valid similarity estimate did not meet this node's confidence threshold.
    LowConfidence {
        /// Zero-based index of the input frame.
        frame: usize,
        /// Confidence of the computed registration.
        actual: f32,
        /// Minimum required confidence.
        minimum: f32,
    },
    /// Control-proxy generation failed for a specific input frame.
    Resize {
        /// Zero-based index of the input frame.
        frame: usize,
        /// Underlying proxy resize error.
        source: ClassicError,
    },
    /// Registered inputs have no shared valid crop at the requested inset.
    NoCommonCrop,
    /// Render-graph resource or pass construction failed.
    Graph(GraphError),
    /// The focus-stack inputs could not be lowered into the render graph.
    FocusStack(FocusStackGraphError),
    /// The focus-pyramid level count is invalid.
    FocusLevels(fluxen_algorithms::FocusStackError),
    /// Contrast-enhancement settings are invalid.
    ContrastConfig(StatisticsGpuError),
    /// Contrast enhancement could not be attached to the graph.
    ContrastAttach(StatisticsGraphError),
    /// The requested sharpen coefficient is invalid.
    Sharpness(ColorEffectError),
    /// The sharpen graph node could not be attached.
    SharpenAttach(EffectError),
    /// A scoped registration worker panicked.
    RegistrationWorkerPanicked,
}

impl<'a> MultifocusNode<'a> {
    /// Creates a registered focus-fusion node from owned CPU image buffers.
    ///
    /// Defaults match the native multifocus example: 200 maximum refinement rounds, automatic
    /// crop with a 1.5% inward inset, six focus levels, sharpen amount 1.0, and contrast disabled.
    pub fn new(images: Vec<ImageBuffer>) -> Self {
        Self::with_images(images.into_iter().map(Cow::Owned).collect())
    }

    /// Creates a node that borrows decoded CPU images during synchronous graph attachment.
    ///
    /// Borrowed images must outlive `RenderGraph::attach`. This avoids copying host pixels when
    /// caller-imported graph textures are supplied. Without external textures, graph upload data
    /// still owns a copy of the pixel bytes after attachment.
    pub fn from_borrowed_images(images: Vec<&'a ImageBuffer>) -> Self {
        Self::with_images(images.into_iter().map(Cow::Borrowed).collect())
    }

    fn with_images(images: Vec<Cow<'a, ImageBuffer>>) -> Self {
        Self {
            images,
            input_textures: None,
            maximum_iterations: 200,
            automatic_crop: true,
            crop_inset_fraction: 0.015,
            focus_levels: 6,
            sharpness: 1.0,
            enhance_contrast: false,
        }
    }

    /// Uses caller-imported graph textures for the images supplied to [`Self::new`].
    ///
    /// Each texture must contain the same RGBA8 pixels and extent as its corresponding CPU image.
    /// CPU image color metadata is validated independently and inherited by the output. The CPU
    /// images remain available for registration and crop preparation; the
    /// supplied graph textures are reused for GPU warping and focus fusion instead of adding
    /// static upload passes. The caller owns binding those textures at execution time, for
    /// example through `GraphSession`.
    pub fn with_input_textures(mut self, input_textures: Vec<TextureId>) -> Self {
        self.input_textures = Some(input_textures);
        self
    }

    /// Sets the maximum total similarity-refinement rounds for each registered frame.
    ///
    /// The value must be non-zero; invalid values return a typed attachment error.
    pub fn with_maximum_iterations(mut self, maximum_iterations: usize) -> Self {
        self.maximum_iterations = maximum_iterations;
        self
    }

    /// Enables or disables a shared valid crop around all registered inputs.
    pub fn with_automatic_crop(mut self, enabled: bool) -> Self {
        self.automatic_crop = enabled;
        self
    }

    /// Sets the fractional inward margin applied to each edge of an automatic crop.
    ///
    /// Values must be finite and in `[0, 0.5)`; invalid values return a typed attachment error.
    pub fn with_crop_inset_fraction(mut self, inset_fraction: f32) -> Self {
        self.crop_inset_fraction = inset_fraction;
        self
    }

    /// Sets the maximum number of Gaussian/Laplacian focus-pyramid levels.
    pub fn with_focus_levels(mut self, levels: u32) -> Self {
        self.focus_levels = levels;
        self
    }

    /// Sets the post-fusion sharpen amount in `[0, 4]`.
    ///
    /// Invalid values return a typed attachment error before CPU registration starts.
    pub fn with_sharpness(mut self, amount: f32) -> Self {
        self.sharpness = amount;
        self
    }

    /// Enables or disables percentile-based GPU auto-levels after focus fusion.
    pub fn with_contrast_enhancement(mut self, enabled: bool) -> Self {
        self.enhance_contrast = enabled;
        self
    }
}

impl GraphNode for MultifocusNode<'_> {
    type Output = MultifocusOutput;
    type Error = MultifocusError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        attach_multifocus(self, graph)
    }
}

impl std::fmt::Display for MultifocusError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InputCount { minimum, actual } => {
                write!(
                    formatter,
                    "multifocus requires at least {minimum} frames, got {actual}"
                )
            }
            Self::InputTextureCount { expected, actual } => write!(
                formatter,
                "multifocus requires {expected} graph input textures, got {actual}"
            ),
            Self::InvalidInputTexture { index } => write!(
                formatter,
                "multifocus graph input texture {} must be a sampled single-layer RGBA8 image matching the source extent",
                index + 1
            ),
            Self::DuplicateInputTexture { index } => write!(
                formatter,
                "multifocus graph input texture {} duplicates an earlier input",
                index + 1
            ),
            Self::InvalidImage { index, source } => {
                write!(
                    formatter,
                    "multifocus frame {} is invalid: {source}",
                    index + 1
                )
            }
            Self::UnsupportedPixelFormat { index, format } => write!(
                formatter,
                "multifocus frame {} uses unsupported pixel format {format:?}; RGBA8 is required",
                index + 1
            ),
            Self::MismatchedExtent { index } => write!(
                formatter,
                "multifocus frame {} does not match the first frame extent",
                index + 1
            ),
            Self::MismatchedColor { index } => write!(
                formatter,
                "multifocus frame {} does not match the first frame color metadata",
                index + 1
            ),
            Self::RegistrationExtent { width, height } => write!(
                formatter,
                "multifocus similarity registration requires at least 8x8 input, got {width}x{height}"
            ),
            Self::InvalidSetting { setting } => {
                write!(formatter, "invalid multifocus setting `{setting}`")
            }
            Self::RegistrationConfig(source) => {
                write!(
                    formatter,
                    "invalid multifocus registration configuration: {source}"
                )
            }
            Self::Registration { frame, source } => write!(
                formatter,
                "multifocus registration failed for frame {}: {source}",
                frame + 1
            ),
            Self::LowConfidence {
                frame,
                actual,
                minimum,
            } => write!(
                formatter,
                "multifocus frame {} registration confidence {actual:.3} is below {minimum:.3}",
                frame + 1
            ),
            Self::Resize { frame, source } => write!(
                formatter,
                "multifocus control-proxy resize failed for frame {}: {source}",
                frame + 1
            ),
            Self::NoCommonCrop => {
                formatter.write_str("multifocus registration has no shared valid crop")
            }
            Self::Graph(source) => {
                write!(formatter, "multifocus graph construction failed: {source}")
            }
            Self::FocusStack(source) => {
                write!(
                    formatter,
                    "multifocus focus-stack construction failed: {source}"
                )
            }
            Self::FocusLevels(source) => {
                write!(
                    formatter,
                    "invalid multifocus focus-pyramid levels: {source}"
                )
            }
            Self::ContrastConfig(source) => {
                write!(
                    formatter,
                    "invalid multifocus contrast configuration: {source}"
                )
            }
            Self::ContrastAttach(source) => {
                write!(
                    formatter,
                    "multifocus contrast node could not attach: {source}"
                )
            }
            Self::Sharpness(source) => {
                write!(formatter, "invalid multifocus sharpen amount: {source}")
            }
            Self::SharpenAttach(source) => {
                write!(
                    formatter,
                    "multifocus sharpen node could not attach: {source}"
                )
            }
            Self::RegistrationWorkerPanicked => {
                formatter.write_str("multifocus registration worker panicked")
            }
        }
    }
}

impl std::error::Error for MultifocusError {}

fn attach_multifocus(
    node: MultifocusNode<'_>,
    graph: &mut RenderGraph,
) -> Result<MultifocusOutput, MultifocusError> {
    const TARGET_PROXY_WIDTH: u32 = 160;
    const TARGET_PROXY_HEIGHT: u32 = 120;
    const MINIMUM_CONFIDENCE: f32 = 0.65;

    if node.images.len() < 2 {
        return Err(MultifocusError::InputCount {
            minimum: 2,
            actual: node.images.len(),
        });
    }
    if let Some(input_textures) = &node.input_textures
        && input_textures.len() != node.images.len()
    {
        return Err(MultifocusError::InputTextureCount {
            expected: node.images.len(),
            actual: input_textures.len(),
        });
    }
    if node.maximum_iterations == 0 {
        return Err(MultifocusError::InvalidSetting {
            setting: "maximum_iterations",
        });
    }
    if node.focus_levels == 0 {
        return Err(MultifocusError::InvalidSetting {
            setting: "focus_levels",
        });
    }
    if !node.crop_inset_fraction.is_finite() || !(0.0..0.5).contains(&node.crop_inset_fraction) {
        return Err(MultifocusError::InvalidSetting {
            setting: "crop_inset_fraction",
        });
    }
    let sharpen = Sharpen::new(node.sharpness).map_err(MultifocusError::Sharpness)?;

    let first = &node.images[0];
    let width = first.width;
    let height = first.height;
    if width < 8 || height < 8 {
        return Err(MultifocusError::RegistrationExtent { width, height });
    }
    let color = first.color;
    for (index, image) in node.images.iter().enumerate() {
        image
            .validate()
            .map_err(|source| MultifocusError::InvalidImage { index, source })?;
        if image.pixel_format != PixelFormat::Rgba8 {
            return Err(MultifocusError::UnsupportedPixelFormat {
                index,
                format: image.pixel_format,
            });
        }
        if image.width != width || image.height != height {
            return Err(MultifocusError::MismatchedExtent { index });
        }
        if image.color != color {
            return Err(MultifocusError::MismatchedColor { index });
        }
    }
    if let Some(input_textures) = &node.input_textures {
        let expected_extent = Extent::new_2d(width, height);
        for (index, &texture) in input_textures.iter().enumerate() {
            if input_textures[..index].contains(&texture) {
                return Err(MultifocusError::DuplicateInputTexture { index });
            }
            let desc = graph.texture_desc(texture).ok_or(MultifocusError::Graph(
                GraphError::UnknownTexture { texture },
            ))?;
            if desc.dimension != ResourceDimension::D2
                || desc.extent != expected_extent
                || desc.format != PixelFormat::Rgba8
                || !desc.usage.contains(TextureUsage::SAMPLED)
                || desc.mip_levels != 1
                || desc.array_layers != 1
            {
                return Err(MultifocusError::InvalidInputTexture { index });
            }
        }
    }

    let preparation_start = Instant::now();
    let proxy_scale = width
        .div_ceil(TARGET_PROXY_WIDTH)
        .max(height.div_ceil(TARGET_PROXY_HEIGHT))
        .min((width / 8).min(height / 8))
        .max(1);
    let proxy_width = width.div_ceil(proxy_scale);
    let proxy_height = height.div_ceil(proxy_scale);
    let proxies = node
        .images
        .iter()
        .enumerate()
        .map(|(index, image)| {
            resize_rgba8(
                &image.pixels,
                image.width,
                image.height,
                proxy_width,
                proxy_height,
                ResizeFilter::Bilinear,
            )
            .map(|proxy| proxy.pixels)
            .map_err(|source| MultifocusError::Resize {
                frame: index,
                source,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    let config = SimilarityRegistrationConfig::new(0.15, 0.75, 1.25, 0.50)
        .and_then(|config| config.with_maximum_iterations(node.maximum_iterations))
        .map_err(MultifocusError::RegistrationConfig)?;
    let registration = SimilarityRegistration::new(config);
    let pair_estimates = estimate_adjacent_pairs(
        &proxies,
        registration,
        proxy_width,
        proxy_height,
        MINIMUM_CONFIDENCE,
    )?;

    let mut cumulative = AffineWarp::identity();
    let mut records = Vec::with_capacity(node.images.len());
    records.push(MultifocusRegistration {
        output_to_input: AffineWarp::identity(),
        confidence: 1.0,
        overlap_ratio: 1.0,
        iterations_used: 0,
    });
    for (frame_index, estimate) in pair_estimates.into_iter().enumerate() {
        let estimate = estimate.map_err(|source| MultifocusError::Registration {
            frame: frame_index + 1,
            source,
        })?;
        if estimate.confidence <= MINIMUM_CONFIDENCE {
            return Err(MultifocusError::LowConfidence {
                frame: frame_index + 1,
                actual: estimate.confidence,
                minimum: MINIMUM_CONFIDENCE,
            });
        }
        cumulative = compose_affine(
            proxy_to_native(
                estimate.reference_to_moving,
                width,
                height,
                proxy_width,
                proxy_height,
            ),
            cumulative,
        );
        records.push(MultifocusRegistration {
            output_to_input: cumulative,
            confidence: estimate.confidence,
            overlap_ratio: estimate.overlap_ratio,
            iterations_used: estimate.iterations_used,
        });
    }

    let (center, safe_scale) = if node.automatic_crop {
        common_crop(&records, width, height).ok_or(MultifocusError::NoCommonCrop)?
    } else {
        (
            [(width as f32 - 1.0) * 0.5, (height as f32 - 1.0) * 0.5],
            1.0,
        )
    };
    let crop_factor = if node.automatic_crop {
        1.0 - 2.0 * node.crop_inset_fraction
    } else {
        1.0
    };
    let output_width = ((width - 1) as f32 * safe_scale * crop_factor).floor() as u32 + 1;
    let output_height = ((height - 1) as f32 * safe_scale * crop_factor).floor() as u32 + 1;
    let crop_start = [
        center[0] - (output_width - 1) as f32 * 0.5,
        center[1] - (output_height - 1) as f32 * 0.5,
    ];
    let output_extent = Extent::new_2d(output_width, output_height);
    let final_warps = records
        .iter()
        .map(|record| compose_crop_translation(record.output_to_input, crop_start))
        .collect::<Vec<_>>();
    let preparation_duration = preparation_start.elapsed();

    let input_textures = node.input_textures;
    let mut aligned = Vec::with_capacity(node.images.len());
    for (index, (image, warp)) in node.images.into_iter().zip(&final_warps).enumerate() {
        let source = if let Some(input_textures) = &input_textures {
            input_textures[index]
        } else {
            let source = graph
                .import_texture(TextureDesc::rgba8_2d(
                    width,
                    height,
                    TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ))
                .map_err(MultifocusError::Graph)?;
            let pixels = match image {
                Cow::Owned(image) => image.pixels,
                Cow::Borrowed(image) => image.pixels.clone(),
            };
            graph
                .add_upload(source, pixels)
                .map_err(MultifocusError::Graph)?;
            source
        };
        aligned.push(
            warp.add_to_graph_with_extent(graph, source, output_extent)
                .map_err(MultifocusError::Graph)?,
        );
    }
    let focused = FocusStack::new(node.focus_levels)
        .map_err(MultifocusError::FocusLevels)?
        .add_to_graph(graph, &aligned)
        .map_err(MultifocusError::FocusStack)?;

    let sharpened = SharpenNode::new(focused, sharpen)
        .attach(graph)
        .map_err(MultifocusError::SharpenAttach)?;
    let texture = if node.enhance_contrast {
        let config =
            AutoLevelsGpuConfig::new(0.01, 0.99).map_err(MultifocusError::ContrastConfig)?;
        AutoLevelsNode::new(sharpened, config)
            .attach(graph)
            .map_err(MultifocusError::ContrastAttach)?
            .image
    } else {
        sharpened
    };

    let registrations = records
        .into_iter()
        .zip(final_warps)
        .map(|(mut record, output_to_input)| {
            record.output_to_input = output_to_input;
            record
        })
        .collect();
    Ok(MultifocusOutput {
        texture,
        extent: output_extent,
        color,
        crop_origin: crop_start,
        safe_scale,
        preparation_duration,
        registrations,
    })
}

fn estimate_adjacent_pairs(
    proxies: &[Vec<u8>],
    registration: SimilarityRegistration,
    width: u32,
    height: u32,
    minimum_confidence: f32,
) -> Result<Vec<Result<SimilarityTransform, SimilarityRegistrationError>>, MultifocusError> {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let pair_count = proxies.len() - 1;
    let worker_count = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(pair_count);
    let next_pair = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let handles = (0..worker_count)
            .map(|_| {
                let next_pair = &next_pair;
                scope.spawn(move || {
                    let mut results = Vec::new();
                    loop {
                        let pair_index = next_pair.fetch_add(1, Ordering::Relaxed);
                        if pair_index >= pair_count {
                            break;
                        }
                        let estimate = registration.estimate_rgba8(
                            &proxies[pair_index],
                            &proxies[pair_index + 1],
                            width,
                            height,
                        );
                        results.push((pair_index, estimate));
                    }
                    results
                })
            })
            .collect::<Vec<_>>();
        let mut ordered = (0..pair_count).map(|_| None).collect::<Vec<_>>();
        for handle in handles {
            let estimates = handle
                .join()
                .map_err(|_| MultifocusError::RegistrationWorkerPanicked)?;
            for (pair_index, estimate) in estimates {
                if let Ok(estimate) = estimate
                    && estimate.confidence <= minimum_confidence
                {
                    ordered[pair_index] = Some(Err(SimilarityRegistrationError::NoReliableMatch {
                        score: estimate.confidence * 2.0 - 1.0,
                    }));
                    continue;
                }
                ordered[pair_index] = Some(estimate);
            }
        }
        Ok(ordered
            .into_iter()
            .map(|estimate| estimate.expect("each adjacent pair is scheduled once"))
            .collect())
    })
}

fn proxy_to_native(
    warp: AffineWarp,
    source_width: u32,
    source_height: u32,
    proxy_width: u32,
    proxy_height: u32,
) -> AffineWarp {
    let scale_x = source_width as f32 / proxy_width as f32;
    let scale_y = source_height as f32 / proxy_height as f32;
    let offset_x = (scale_x - 1.0) * 0.5;
    let offset_y = (scale_y - 1.0) * 0.5;
    AffineWarp::new(
        [
            warp.x[0],
            warp.x[1] * scale_x / scale_y,
            scale_x * warp.x[2] + offset_x * (1.0 - warp.x[0])
                - offset_y * (scale_x / scale_y) * warp.x[1],
        ],
        [
            warp.y[0] * scale_y / scale_x,
            warp.y[1],
            scale_y * warp.y[2] - offset_x * (scale_y / scale_x) * warp.y[0]
                + offset_y * (1.0 - warp.y[1]),
        ],
    )
}

fn common_crop(
    records: &[MultifocusRegistration],
    width: u32,
    height: u32,
) -> Option<([f32; 2], f32)> {
    let mut low = 0.0_f32;
    let mut high = 1.0_f32;
    let mut best = Vec::new();
    for _ in 0..28 {
        let scale = (low + high) * 0.5;
        let polygon = valid_crop_centers(records, width, height, scale);
        if polygon.len() >= 3 {
            low = scale;
            best = polygon;
        } else {
            high = scale;
        }
    }
    if low < 0.05 || best.len() < 3 {
        return None;
    }
    let center = best.iter().fold([0.0, 0.0], |sum, point| {
        [sum[0] + point[0], sum[1] + point[1]]
    });
    let count = best.len() as f32;
    Some(([center[0] / count, center[1] / count], low))
}

fn valid_crop_centers(
    records: &[MultifocusRegistration],
    width: u32,
    height: u32,
    scale: f32,
) -> Vec<[f32; 2]> {
    let half_width = (width - 1) as f32 * scale * 0.5;
    let half_height = (height - 1) as f32 * scale * 0.5;
    let mut polygon = vec![
        [0.0, 0.0],
        [(width - 1) as f32, 0.0],
        [(width - 1) as f32, (height - 1) as f32],
        [0.0, (height - 1) as f32],
    ];
    for record in records {
        let warp = record.output_to_input;
        let radius_x = warp.x[0].abs() * half_width + warp.x[1].abs() * half_height;
        let radius_y = warp.y[0].abs() * half_width + warp.y[1].abs() * half_height;
        polygon = clip_half_plane(
            &polygon,
            warp.x[0],
            warp.x[1],
            (width - 2) as f32 - 1.0 - radius_x - warp.x[2],
        );
        polygon = clip_half_plane(&polygon, -warp.x[0], -warp.x[1], warp.x[2] - radius_x - 1.0);
        polygon = clip_half_plane(
            &polygon,
            warp.y[0],
            warp.y[1],
            (height - 2) as f32 - 1.0 - radius_y - warp.y[2],
        );
        polygon = clip_half_plane(&polygon, -warp.y[0], -warp.y[1], warp.y[2] - radius_y - 1.0);
        if polygon.len() < 3 {
            return Vec::new();
        }
    }
    polygon
}

fn clip_half_plane(
    polygon: &[[f32; 2]],
    normal_x: f32,
    normal_y: f32,
    limit: f32,
) -> Vec<[f32; 2]> {
    if polygon.is_empty() {
        return Vec::new();
    }
    let mut clipped = Vec::new();
    let mut previous = *polygon.last().expect("non-empty polygon");
    let mut previous_distance = normal_x * previous[0] + normal_y * previous[1] - limit;
    for current in polygon.iter().copied() {
        let current_distance = normal_x * current[0] + normal_y * current[1] - limit;
        if (previous_distance <= 0.0) != (current_distance <= 0.0) {
            let fraction = previous_distance / (previous_distance - current_distance);
            clipped.push([
                previous[0] + fraction * (current[0] - previous[0]),
                previous[1] + fraction * (current[1] - previous[1]),
            ]);
        }
        if current_distance <= 0.0 {
            clipped.push(current);
        }
        previous = current;
        previous_distance = current_distance;
    }
    clipped
}

fn compose_crop_translation(warp: AffineWarp, start: [f32; 2]) -> AffineWarp {
    AffineWarp::new(
        [
            warp.x[0],
            warp.x[1],
            warp.x[0] * start[0] + warp.x[1] * start[1] + warp.x[2],
        ],
        [
            warp.y[0],
            warp.y[1],
            warp.y[0] * start[0] + warp.y[1] * start[1] + warp.y[2],
        ],
    )
}

fn compose_affine(outer: AffineWarp, inner: AffineWarp) -> AffineWarp {
    AffineWarp::new(
        [
            outer.x[0] * inner.x[0] + outer.x[1] * inner.y[0],
            outer.x[0] * inner.x[1] + outer.x[1] * inner.y[1],
            outer.x[0] * inner.x[2] + outer.x[1] * inner.y[2] + outer.x[2],
        ],
        [
            outer.y[0] * inner.x[0] + outer.y[1] * inner.y[0],
            outer.y[0] * inner.x[1] + outer.y[1] * inner.y[1],
            outer.y[0] * inner.x[2] + outer.y[1] * inner.y[2] + outer.y[2],
        ],
    )
}

/// A facade node for the existing GPU equalization lowering.
pub struct EqualizationNode {
    input: TextureId,
    config: EqualizationConfig,
}

/// A facade node for percentile-based GPU auto-levels.
pub struct AutoLevelsNode {
    input: TextureId,
    config: AutoLevelsGpuConfig,
}

impl AutoLevelsNode {
    /// Creates an auto-levels node with explicit percentile bounds.
    pub const fn new(input: TextureId, config: AutoLevelsGpuConfig) -> Self {
        Self { input, config }
    }
}

impl GraphNode for AutoLevelsNode {
    type Output = GpuEqualizationGraphOutput;
    type Error = StatisticsGraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        let config =
            AutoLevelsGpuConfig::new(self.config.low_percentile, self.config.high_percentile)
                .map_err(StatisticsGraphError::Plan)?;
        statistics_plan_for_input(graph, self.input, |builder| {
            builder.build_auto_levels(config)
        })?
        .add_auto_levels_to_graph(graph, self.input)
    }
}

impl EqualizationNode {
    /// Creates an equalization node for a graph-local input texture.
    pub const fn new(input: TextureId, config: EqualizationConfig) -> Self {
        Self { input, config }
    }
}

impl GraphNode for EqualizationNode {
    type Output = GpuEqualizationGraphOutput;
    type Error = StatisticsGraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        statistics_plan_for_input(graph, self.input, |builder| {
            builder.build_equalization(self.config)
        })?
        .add_equalization_to_graph(graph, self.input)
    }
}

/// A facade node for the histogram and reduction portion of GPU statistics.
pub struct HistogramNode {
    input: TextureId,
}

impl HistogramNode {
    /// Creates a brightness-histogram node for a graph-local input texture.
    pub const fn new(input: TextureId) -> Self {
        Self { input }
    }
}

impl GraphNode for HistogramNode {
    type Output = GpuHistogramGraphOutput;
    type Error = StatisticsGraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        statistics_plan_for_input(
            graph,
            self.input,
            GpuStatisticsGraphBuilder::build_histogram,
        )?
        .add_histogram_to_graph(graph, self.input)
    }
}

fn statistics_plan_for_input(
    graph: &RenderGraph,
    input: TextureId,
    build: impl FnOnce(GpuStatisticsGraphBuilder) -> Result<GpuStatisticsPlan, StatisticsGpuError>,
) -> Result<GpuStatisticsPlan, StatisticsGraphError> {
    let descriptor = graph
        .texture_desc(input)
        .ok_or(GraphError::UnknownTexture { texture: input })?;
    if descriptor.dimension != fluxen_core::ResourceDimension::D2 {
        return Err(StatisticsGraphError::UnsupportedInputDimension {
            actual: descriptor.dimension,
        });
    }
    build(GpuStatisticsGraphBuilder::new(
        descriptor.extent,
        descriptor.format,
    ))
    .map_err(StatisticsGraphError::Plan)
}

/// A direct graph node for bounded in-place GPU watershed propagation.
pub struct WatershedNode {
    labels: BufferId,
    foreground: BufferId,
    config: GpuWatershedConfig,
}

impl WatershedNode {
    /// Creates a watershed node from a validated bounded GPU configuration.
    pub const fn new(labels: BufferId, foreground: BufferId, config: GpuWatershedConfig) -> Self {
        Self {
            labels,
            foreground,
            config,
        }
    }
}

impl GraphNode for WatershedNode {
    type Output = WatershedOutput;
    type Error = GraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.config
            .add_to_graph(graph, self.labels, self.foreground)
    }
}

/// A typed facade adapter for a one-texture algorithm graph builder.
pub trait UnaryGraphOperation {
    /// Validation or graph-construction error returned by the delegated builder.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Adds the operation to an existing graph without submitting backend work.
    fn attach_unary(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, Self::Error>;
}

/// Carries one graph input and delegates to an existing unary algorithm builder.
pub struct UnaryAlgorithmNode<O> {
    input: TextureId,
    operation: O,
}

impl<O> UnaryAlgorithmNode<O> {
    /// Creates a generic facade node for a unary graph operation.
    pub const fn new(input: TextureId, operation: O) -> Self {
        Self { input, operation }
    }
}

impl<O: UnaryGraphOperation> GraphNode for UnaryAlgorithmNode<O> {
    type Output = TextureId;
    type Error = O::Error;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.operation.attach_unary(graph, self.input)
    }
}

impl UnaryGraphOperation for Fft2d {
    type Error = GraphError;

    fn attach_unary(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, Self::Error> {
        self.add_to_graph(graph, input)
    }
}

impl UnaryGraphOperation for RollingShutterCorrection {
    type Error = GraphError;

    fn attach_unary(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, Self::Error> {
        self.add_to_graph(graph, input)
    }
}

impl UnaryGraphOperation for StabilizationTransform {
    type Error = GraphError;

    fn attach_unary(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, Self::Error> {
        self.add_to_graph(graph, input)
    }
}

impl UnaryGraphOperation for LuminanceSourceExtraction {
    type Error = GraphError;

    fn attach_unary(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, Self::Error> {
        self.add_to_graph(graph, input)
    }
}

/// A named one-input FFT graph node.
pub struct FftNode {
    inner: UnaryAlgorithmNode<Fft2d>,
}

impl FftNode {
    /// Creates a forward FFT node for a power-of-two extent.
    pub fn forward(input: TextureId, width: u32, height: u32) -> Result<Self, FftError> {
        Ok(Self {
            inner: UnaryAlgorithmNode::new(input, Fft2d::forward(width, height)?),
        })
    }

    /// Creates an inverse FFT node for a power-of-two extent.
    pub fn inverse(input: TextureId, width: u32, height: u32) -> Result<Self, FftError> {
        Ok(Self {
            inner: UnaryAlgorithmNode::new(input, Fft2d::inverse(width, height)?),
        })
    }
}

impl GraphNode for FftNode {
    type Output = TextureId;
    type Error = GraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.inner.attach(graph)
    }
}

/// A direct two-frame dense optical-flow graph node.
pub struct DenseOpticalFlowNode {
    reference: TextureId,
    current: TextureId,
    operation: DenseOpticalFlow,
}

/// GPU-resident dense optical-flow image and its channel semantics.
///
/// `texture` is RGBA32Float with channels `(dx, dy, confidence, 1)`. The vector maps a pixel
/// from the reference frame to the current frame in source pixels per frame. Confidence is
/// normalized to `[0, 1]`; the fourth channel is constant `1.0`. Border and singular-window
/// samples are `(0, 0, 0, 1)`. Attachment does not read back or convert the texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseOpticalFlowOutput {
    /// Graph-local RGBA32Float texture containing the flow samples.
    pub texture: TextureId,
    /// Extent, vector direction, and units for the first two channels.
    pub field: fluxen_core::MotionFieldDesc,
    /// Normalized confidence semantics for the third channel.
    pub confidence: fluxen_core::ConfidenceFieldDesc,
    /// Pixel format of the packed four-channel output texture.
    pub pixel_format: PixelFormat,
}

impl DenseOpticalFlowNode {
    /// Creates a dense-flow node after validating the image extent and window radius.
    pub fn new(
        reference: TextureId,
        current: TextureId,
        width: u32,
        height: u32,
        window_radius: u32,
    ) -> Result<Self, MotionError> {
        Ok(Self {
            reference,
            current,
            operation: DenseOpticalFlow::new(width, height, window_radius)?,
        })
    }

    /// Creates a dense-flow node using the dimensions encoded by the operation.
    pub fn from_operation(
        reference: TextureId,
        current: TextureId,
        operation: DenseOpticalFlow,
    ) -> Self {
        Self {
            reference,
            current,
            operation,
        }
    }
}

impl GraphNode for DenseOpticalFlowNode {
    type Output = DenseOpticalFlowOutput;
    type Error = GraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        let texture = self
            .operation
            .add_to_graph(graph, self.reference, self.current)?;
        let descriptor = graph
            .texture_desc(texture)
            .expect("dense optical-flow builder creates its output texture");
        let field = fluxen_core::MotionFieldDesc::new(
            descriptor.extent,
            fluxen_core::MotionVectorConvention::ReferenceToCurrent,
            fluxen_core::MotionVectorUnits::PixelsPerFrame,
        )
        .expect("dense optical-flow dimensions are nonzero");
        let confidence = fluxen_core::ConfidenceFieldDesc::normalized(descriptor.extent)
            .expect("dense optical-flow dimensions are nonzero");
        Ok(DenseOpticalFlowOutput {
            texture,
            field,
            confidence,
            pixel_format: descriptor.format,
        })
    }
}

/// A direct two-frame phase-correlation graph node.
pub struct PhaseCorrelationNode {
    reference: TextureId,
    current: TextureId,
    operation: PhaseCorrelation,
}

impl PhaseCorrelationNode {
    /// Creates a phase-correlation node for a power-of-two frame extent.
    pub fn new(
        reference: TextureId,
        current: TextureId,
        width: u32,
        height: u32,
    ) -> Result<Self, FftError> {
        Ok(Self {
            reference,
            current,
            operation: PhaseCorrelation::new(width, height)?,
        })
    }

    /// Creates a phase-correlation node from an already validated operation.
    pub const fn from_operation(
        reference: TextureId,
        current: TextureId,
        operation: PhaseCorrelation,
    ) -> Self {
        Self {
            reference,
            current,
            operation,
        }
    }
}

impl GraphNode for PhaseCorrelationNode {
    type Output = TextureId;
    type Error = GraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.operation
            .add_to_graph(graph, self.reference, self.current)
    }
}

/// A named graph node for rolling-shutter correction.
pub struct RollingShutterNode {
    inner: UnaryAlgorithmNode<RollingShutterCorrection>,
}

impl RollingShutterNode {
    /// Creates a rolling-shutter node from a validated row model.
    pub const fn new(input: TextureId, operation: RollingShutterCorrection) -> Self {
        Self {
            inner: UnaryAlgorithmNode::new(input, operation),
        }
    }
}

impl GraphNode for RollingShutterNode {
    type Output = TextureId;
    type Error = GraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.inner.attach(graph)
    }
}

/// A named graph node for camera-trajectory stabilization.
pub struct StabilizationNode {
    inner: UnaryAlgorithmNode<StabilizationTransform>,
}

impl StabilizationNode {
    /// Creates a stabilization node from a validated transform and crop policy.
    pub const fn new(input: TextureId, operation: StabilizationTransform) -> Self {
        Self {
            inner: UnaryAlgorithmNode::new(input, operation),
        }
    }
}

impl GraphNode for StabilizationNode {
    type Output = TextureId;
    type Error = GraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.inner.attach(graph)
    }
}

/// A named graph node for luminance extraction used by lens-flare tracking.
pub struct FlareSourceExtractionNode {
    inner: UnaryAlgorithmNode<LuminanceSourceExtraction>,
}

impl FlareSourceExtractionNode {
    /// Creates a source-extraction node with validated threshold and softness.
    pub fn new(input: TextureId, threshold: f32, softness: f32) -> Result<Self, TrackingError> {
        Ok(Self {
            inner: UnaryAlgorithmNode::new(
                input,
                LuminanceSourceExtraction::new(threshold, softness)?,
            ),
        })
    }
}

impl GraphNode for FlareSourceExtractionNode {
    type Output = TextureId;
    type Error = GraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.inner.attach(graph)
    }
}

/// A graph node that reduces a confidence map into per-source flare visibility.
pub struct FlareVisibilityNode {
    confidence_map: TextureId,
    sources: FlareSourceSet,
    reduction: SourceConfidenceReduction,
}

impl FlareVisibilityNode {
    /// Creates a visibility node with explicit source positions and reduction policy.
    pub fn new(
        confidence_map: TextureId,
        sources: FlareSourceSet,
        threshold: f32,
        softness: f32,
    ) -> Result<Self, TrackingError> {
        Ok(Self {
            confidence_map,
            sources,
            reduction: SourceConfidenceReduction::new(threshold, softness)?,
        })
    }
}

impl GraphNode for FlareVisibilityNode {
    type Output = TextureId;
    type Error = GraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.reduction
            .add_to_graph(graph, self.confidence_map, &self.sources)
    }
}

/// A named temporal denoise graph node with an explicit history binding.
pub struct TemporalDenoiseNode {
    inner: TemporalNode<TemporalDenoiseEffect>,
}

impl TemporalDenoiseNode {
    /// Creates a temporal denoise node that must be bound to history before attachment.
    pub const fn new(input: TextureId, config: fluxen_algorithms::TemporalDenoise) -> Self {
        Self {
            inner: TemporalNode::new(input, TemporalDenoiseEffect::new(config)),
        }
    }

    /// Binds the graph-local persistent history texture.
    pub const fn with_history(mut self, history: TextureId) -> Self {
        self.inner = self.inner.with_history_texture(history);
        self
    }
}

impl GraphNode for TemporalDenoiseNode {
    type Output = TextureId;
    type Error = EffectError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.inner.attach(graph)
    }
}

/// A named temporal blend graph node with an explicit history binding.
pub struct TemporalBlendNode {
    inner: TemporalNode<TemporalBlendEffect>,
}

impl TemporalBlendNode {
    /// Creates a temporal blend node that must be bound to history before attachment.
    pub const fn new(input: TextureId, config: fluxen_algorithms::TemporalBlend) -> Self {
        Self {
            inner: TemporalNode::new(input, TemporalBlendEffect::new(config)),
        }
    }

    /// Binds the graph-local persistent history texture.
    pub const fn with_history(mut self, history: TextureId) -> Self {
        self.inner = self.inner.with_history_texture(history);
        self
    }
}

impl GraphNode for TemporalBlendNode {
    type Output = TextureId;
    type Error = EffectError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        self.inner.attach(graph)
    }
}
