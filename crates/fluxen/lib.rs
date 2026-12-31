//! Graph-based image and video processing for Rust.
//!
//! Build processing operations with [`graph::RenderGraph`] and run frames with
//! `GraphSession` (with the `wgpu` feature). The default features provide the wgpu backend and FFmpeg media
//! integration; disable default features when those dependencies are not needed.
//!
//! See the [project documentation](https://github.com/Fluxen-Graphics-Software/fluxen) for
//! examples and feature-specific platform requirements.
//!
//! # Build a graph
//!
//! ```
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use fluxen::graph::{RenderGraph, SobelNode};
//! use fluxen::prelude::{TextureDesc, TextureUsage};
//!
//! let mut graph = RenderGraph::new();
//! let input = graph.import_texture(TextureDesc::rgba8_2d(
//!     640,
//!     480,
//!     TextureUsage::SAMPLED | TextureUsage::COPY_DST,
//! ))?;
//! let output = graph.attach(SobelNode::new(input))?;
//! let plan = graph.finish()?;
//! # let _ = (output, plan);
//! # Ok(())
//! # }
//! ```
//!
//! This example constructs a plan without submitting GPU work. To process frames with `wgpu`,
//! pass the unfinished graph to `graph::GraphSession::for_frames` and call `process_frame`.
//! The session prepares the input upload. See the package README for a complete example.
//!
//! This is the only crate application code should depend on. The workspace crates that power
//! this facade are implementation details and may be reorganized without changing the public
//! import path.

pub use fluxen_algorithms::{
    AdaptiveThreshold, AffineWarp, AutoLevelsConfig, AutoLevelsGpuConfig, BilinearTranslationWarp,
    BinaryMorphologyConfig, BinaryWatershedLabel, BinaryWatershedOptions, BinaryWatershedResult,
    Blend, BlendError, BlendMode, BlurError, BrightnessContrast, ChannelShuffle, ClassicError,
    ColorConversion, ColorEffectError, ColorGrade, ColorGradeBuilder, ColorPrimaries, ColorProfile,
    ColorRange, ColorTransform, Complex32, CropRect, Curves, Deflicker, DenseMotionField,
    DenseMotionVector, DenseOpticalFlow, EqualizationConfig, Exposure, Fft2d, FftError,
    FlareAnimation, FlareColor, FlareElement, FlareElementId, FlareElementSpec, FlareError,
    FlareFlickerMode, FlareFrame, FlareOcclusion, FlareOcclusionChannel, FlareOutput, FlareSource,
    FlareSourceSet, FlipAxis, FrameInterpolation, Gamma, GaussianBlur, GpuEqualizationGraphOutput,
    GpuHistogramGraphOutput, GpuStatisticsGraphBuilder, GpuStatisticsPlan, GpuWatershedConfig,
    GpuWatershedError, GpuWatershedReport, GpuWatershedTiePolicy, GrayscaleMorphologyConfig,
    Histogram, HistogramAlphaPolicy, HistogramConfig, HistogramDomain, HistogramRange, HueRotate,
    LensFlare, Levels, LiftGammaGain, LuminanceSourceExtraction, LuminanceTracker,
    LuminanceTracking, Lut3d, MorphologyAlphaPolicy, MorphologyChannelPolicy, MorphologyConfig,
    MorphologyError, MorphologyGraphError, MorphologyOperation, MorphologyRadius,
    MorphologyTransform, MotionError, MotionSequenceError, MotionVector, OutOfRangePolicy,
    PercentileRange, PhaseCorrelation, ProjectiveWarp, PseudocolorPalette, QuarterTurn,
    ResizeFilter, RgbaChannel, RollingShutterCorrection, Saturation, Sharpen, ShuffleError,
    ShuffleSource, Sobel, SobelError, SourceConfidenceReduction, StabilizationConfig,
    StabilizationCrop, StabilizationTransform, StatisticsError, StatisticsGpuError,
    StatisticsGraphError, TemporalBlend, TemporalDenoise, TemporalError, TrackedFlareSource,
    TrackingError, TrajectoryError, TrajectoryPoint, TransferFunction, TranslationEstimate,
    TranslationWarp, Vibrance, WatershedConnectivity, WhiteBalance, adaptive_threshold_rgba8,
    align_brightness_rgba8, align_brightness_rgba32f, auto_contrast_rgba8, auto_levels_rgba8,
    binary_watershed, black_hat_rgba8, blur_rgba8, blur_rgba8_tiled, brightness_contrast_rgba8,
    brightness_histogram_rgba8, brightness_histogram_rgba32f, closing_rgba8, color_grade_rgba8,
    color_grade_with_lut_rgba8, crop_rgba8, cross_correlate_rgba8, dense_optical_flow_rgba8,
    dense_optical_flow_rgba8_tiled, detect_luminance_sources_rgba8, dilate_rgba8,
    equalize_brightness_rgba8, equalize_rgb_rgba8, erode_rgba8, exposure_rgba8, fft_2d, flip_rgba8,
    gamma_rgba8, grayscale_rgba8, hue_rotate_rgba8, ifft_2d, interpolate_rgba8, laplacian_rgba8,
    lens_flare_animated_rgba8, lens_flare_rgba8, levels_rgba8, lift_gamma_gain_rgba8,
    morphological_gradient_rgba8, negative_rgba8, opening_rgba8, phase_correlate_rgba8,
    pseudocolor_rgba8, resize_rgba8, rgb_histograms_rgba8, rolling_shutter_rgba8,
    rotate_quarter_rgba8, saturation_rgba8, smooth_trajectory, sobel_rgba8,
    stabilization_corrections, temporal_blend_rgba8, temporal_denoise_rgba8, threshold_rgba8,
    top_hat_rgba8, trajectory_from_dense_motion, translation_from_correlation_surface,
    vibrance_rgba8, warp_rgba8_affine, warp_rgba8_bilinear_translation, warp_rgba8_projective,
    warp_rgba8_translation, white_balance_rgba8,
};
pub use fluxen_core::scientific::{
    AffineTransform, Axis, AxisSet, AxisType, CoordinateTransform, PhysicalCalibration, ScalarType,
    ScientificDescriptorError, ScientificImageDesc, TensorDesc, TensorLayout, Unit,
};
pub use fluxen_core::{
    AllocationError, AlphaMode, BorderPolicy, BufferDesc, BufferError, BufferRange,
    BufferRangeError, BufferUsage, CancellationToken, ChannelRole, ColorMetadata, ColorSpace,
    ConfidenceFieldDesc, DescriptorError, DiscontinuityPolicy, Extent, Frame, FrameContinuity,
    FrameDesc, FrameError, FrameHistory, FrameTimeline, HistoryError, ImageBuffer, ImageDesc,
    ImageKind, MemoryBudget, MotionFieldDesc, MotionVectorConvention, MotionVectorUnits,
    PixelFormat, Progress, ProgressReporter, ResourceDimension, Roi, RoiError, TemporalFrameAction,
    TemporalRequirements, TemporalScheduleError, TemporalScheduler, TextureDesc, TextureUsage,
    TileCoord, TileError, TileGrid, TileGridError, TileIter, TileShape, TileWindow, TimelineError,
    Timestamp,
};
pub use fluxen_fx::{
    AffineWarpEffect, BilinearTranslationWarpEffect, BlendEffect, BrightnessContrastEffect,
    ColorGradeEffect, CurvesEffect, DeflickerEffect, DispatchShape, ExposureEffect,
    FlareOcclusionBinding, FlareSourceConfidenceBinding, FrameInterpolationEffect, GammaEffect,
    GaussianBlurEffect, HueRotateEffect, LensFlareEffect, LevelsEffect, LiftGammaGainEffect,
    Lut3dEffect, MorphologyEffect, ProjectiveWarpEffect, RollingShutterEffect, SaturationEffect,
    ShaderEffect, ShaderPass, SharpenEffect, SobelEffect, StabilizationEffect, TemporalBlendEffect,
    TemporalDenoiseEffect, TranslationWarpEffect, VibranceEffect,
};
pub use fluxen_gpu::{
    Access, AllocationClass, AllocationInspection, AllocationPlan, AllocationReport,
    AllocationResource, AllocationReuseLevel, AllocationSlot, AllocationSlotId, AutoTilePolicy,
    AutoTilePolicyError, Backend, BackendApi, BackendCapabilities, BufferBinding,
    BufferComputePass, BufferId, BufferResource, ComputePass, DeviceIdentity, ExecutionReport,
    ExecutionSegment, ExecutionSelection, ExecutionSelectionError, Executor, ExternalAllocationId,
    ExternalExecutionState, ExternalInferencePass, ExternalMemoryKind, ExternalOperationIdentity,
    ExternalPassExecutor, ExternalProviderCapabilities, ExternalResourceLease,
    ExternalTensorBinding, FusionBarrier, FusionCandidate, FusionExecutionReport,
    FusionExplanation, FusionReport, GraphBindingError, GraphError, GraphInputs, GraphOutputs,
    InferencePlacement, InputBinding, InputResource, IoBindingCapabilities, IoBindingPlan,
    MemoryAccess, MemoryOwner, MixedComputePass, OptimizationReport, OutputBinding,
    OutputBindingError, OutputResource, Pass, PassId, PlanStep, PlanSteps, PointwiseAlphaBehavior,
    PointwiseEvaluationError, PointwiseFusionError, PointwiseNumericDomain, PointwiseOperation,
    PointwisePrecision, PointwiseSemantics, ProviderExecutionReport, ProviderKind, ProviderPolicy,
    RenderGraph, RenderPlan, ReportUnavailable, ReportValue, ResolvedIoBinding, ResourceAllocation,
    ResourceLifetime, SegmentedEvent, SegmentedExecution, SegmentedExecutionError,
    SegmentedExecutionReport, SegmentedExecutor, ShaderId, StepId, SubmissionStatus, SyncMechanism,
    SyncProducer, SynchronizationToken, TensorConversionExecution, TensorConversionExecutionError,
    TensorConversionKind, TensorConversionPass, TensorConversionPlacement, TensorDescriptor,
    TensorDescriptorError, TensorDimension, TensorId, TensorInteropCapabilities, TensorMemory,
    TensorResource, TensorShape, TextureAllocationInspection, TextureId, TextureLifetime,
    TextureResource, TileExecutionError, TileExecutionPlan, TileExecutionReport, TileLoweringError,
    TilePassCompatibility, TilePassRejection, TilePlanError, ZeroCopyError,
    ZeroCopyExecutionReport, ZeroCopyPlan, ZeroCopyRequest, ZeroCopyStrictness,
};
#[cfg(feature = "ffmpeg")]
pub use fluxen_io::{
    CachePaths, CacheReader, CachingFrameStream, Error, FrameDecoder, FrameEnvelope, FramePayload,
    FrameRate, FrameRateSpec, FrameSequence, FrameSink, FrameStream, FrameWriter, Input, Output,
    PackedImage, PixelFormat as IoPixelFormat, Result, SequenceFormat, StillImageFormat, TimeBase,
    TimelineStream, VideoCodec, VideoPacketWriter,
};
#[cfg(feature = "ffmpeg")]
pub use fluxen_io::{
    DeepImageChannel, DeepImageLayer, ExrBlock, ExrCapabilities, ExrFeaturePolicy, ExrLayout,
    ExrPartSpec, ExrSampleType, ImageChannel, ImageDocument, ImageLayer, ImageMetadata, ImagePart,
    ImagePlane, MultipartImageDocument, PlaneSelection,
};
#[cfg(feature = "ome-zarr")]
pub use fluxen_io::{
    OmeZarrDataset, ZarrExecutionConfig, ZarrExecutionReport, read_ome_zarr, write_ome_zarr,
};
#[cfg(any(feature = "ome-tiff", feature = "ome-zarr"))]
pub use fluxen_io::{ScientificDatasetFile, ScientificFormatError, ScientificFormatSupport};
#[cfg(feature = "ome-tiff")]
pub use fluxen_io::{read_ome_tiff, write_ome_tiff};
#[cfg(all(feature = "metal", target_os = "macos"))]
pub use fluxen_metal::{MetalBackend, MetalEncoder, MetalError, MetalSubmission};
#[cfg(feature = "onnx")]
pub use fluxen_onnx::{
    CudaZeroCopyCertificate, CudaZeroCopyError, CudaZeroCopyRuntime, InferenceBuildError,
    InferenceError, InferenceOpBuilder, InferenceOutputs, InferenceReport, OnnxModel,
    OutputLookupError, ProviderCapabilities, RuntimeConfig, Tensor, TensorError, TransferMetrics,
};
#[cfg(feature = "scientific")]
pub use fluxen_science::{
    BinaryMask, BoundingBox, Centroid, ComponentConfig, Connectivity, ContourPoint, DistanceMetric,
    DistanceTransformConfig, LabelId, LabelImage, MaskStorage, MeasurementUnit, MeasurementValue,
    ObjectContour, ProbabilityMap, RegionColumn, RegionId, RegionRecord, RegionTable,
    RegionTableSchema, ScienceError, connected_components, connected_components_with_config,
    distance_transform, distance_transform_with_config,
};
#[cfg(feature = "wgpu")]
pub use fluxen_wgpu::{
    BufferReadback, BufferReadbackTicket, GpuHistory, GpuTemporalSession, ReadbackTicket,
    StorageBuffer, StorageBufferAccess, StorageBufferBinding, StorageBufferDescriptor,
    StorageBufferUsage, StorageComputePass, TemporalSessionError, WgpuBackend, WgpuBackendError,
    WgpuEncoder, WgpuHostTensorBridge, WgpuStorageCapabilities, WgpuSubmission,
};

/// The small set of types commonly needed to construct and execute a graph.
///
/// Domain-specific algorithms and effects intentionally stay out of this module. Import them
/// from [`algorithms`], [`effects`], or [`color`] so adding a new feature does not silently change
/// every wildcard prelude import.
pub mod prelude {
    pub use crate::{
        AlphaMode, BufferDesc, BufferRange, BufferUsage, ColorMetadata, ColorSpace, Extent, Frame,
        FrameDesc, FrameError, GraphError, ImageBuffer, ImageDesc, ImageKind, PixelFormat,
        ResourceDimension, ShaderEffect, TextureDesc, TextureUsage, Timestamp,
    };

    #[cfg(feature = "ffmpeg")]
    pub use crate::{FrameEnvelope, FramePayload, FrameStream, PackedImage, Result};
}

/// Backend-neutral CPU image buffers for callers that supply frames themselves.
pub mod frame {
    pub use fluxen_core::{BufferError, Frame, FrameError, ImageBuffer};
}

/// Bounded PNG decoding and straight RGBA8 encoding without FFmpeg.
#[cfg(feature = "png")]
pub mod png;

/// Backend-independent image algorithms and their deterministic reference contracts.
///
/// The module is the canonical home for algorithm configuration types, CPU reference helpers,
/// graph builders, and the checked-in shader sources used by portable effects.
///
/// Fit a sampling transform from four output pins to their matching input locations.
///
/// ```
/// use fluxen::algorithms::ProjectiveWarp;
///
/// let input = [[1., 1.], [8., 1.], [8., 6.], [1., 6.]];
/// let output = [[2., 1.], [7., 1.], [8., 6.], [1., 6.]];
/// let warp = ProjectiveWarp::from_quads(output, input, [10, 8])?;
/// assert_eq!(warp.matrix[8], 1.0);
/// # Ok::<(), fluxen::algorithms::MotionError>(())
/// ```
///
/// Estimate motion from unordered observations and sample the reference on the current grid.
///
/// ```
/// use fluxen::algorithms::{PlanarDirection, PlanarFit, PlanarPair};
///
/// let mut pairs = [[1., 1.], [8., 1.], [8., 6.], [1., 6.], [3., 4.], [5., 2.]]
///     .into_iter()
///     .enumerate()
///     .map(|(id, [x, y])| PlanarPair {
///         id: id as u64,
///         reference: [x, y],
///         current: [x + 1., y],
///     })
///     .collect::<Vec<_>>();
/// pairs[5].current = [2., 7.];
/// let fit = PlanarFit::estimate(&pairs, 0.25)?;
/// assert_eq!(fit.inlier_count(), 5);
/// let warp = fit.warp(PlanarDirection::CurrentToReference, [10, 8])?;
/// assert_eq!(warp.matrix[2], -1.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// Bound a key drag to avoid crossing neighboring keys.
///
/// ```
/// use fluxen::algorithms::animation::{
///     CurveKey, Interpolation, KeySelection, move_keys, movement_bounds,
/// };
/// let keys = [
///     CurveKey { frame: 2, value: 1., interpolation: Interpolation::Linear },
///     CurveKey { frame: 6, value: 3., interpolation: Interpolation::Hold },
/// ];
/// let channels = [KeySelection { keys: &keys, indices: &[0] }];
/// let bounds = movement_bounds(&channels)?;
/// let delta = 10.clamp(*bounds.start(), *bounds.end());
/// let edited = move_keys(&channels, delta)?;
/// assert_eq!(edited[0][0].frame, 5);
/// # Ok::<(), fluxen::algorithms::animation::EditError>(())
/// ```
pub mod algorithms {
    pub use fluxen_algorithms::*;

    #[cfg(all(feature = "internal-candidate-tests", feature = "wgpu"))]
    pub use crate::watershed_page_session::{
        ObjectWatershedPagedSession, ObjectWatershedPagedSessionError,
    };

    /// Checked-in WGSL sources for custom effects and backend validation.
    pub mod shaders {
        pub use fluxen_algorithms::{
            APPLY_MASK_WGSL, BLEND_WGSL, BRIGHTNESS_CONTRAST_WGSL, COLOR_CONVERSION_WGSL,
            COLOR_GRADE_LUT_WGSL, COLOR_GRADE_WGSL, CURVES_WGSL, DENSE_OPTICAL_FLOW_WGSL,
            EXPOSURE_WGSL, FFT_BIT_REVERSE_WGSL, FFT_STAGE_WGSL, GAMMA_WGSL,
            GAUSSIAN_HORIZONTAL_WGSL, GAUSSIAN_VERTICAL_WGSL, GPU_RGBA8_HISTOGRAM_STORAGE_WGSL,
            GPU_STATISTICS_APPLY_LUT_WGSL, GPU_STATISTICS_BUILD_EQUALIZATION_LUT_WGSL,
            GPU_STATISTICS_BUILD_HISTOGRAM_WGSL, GPU_STATISTICS_BUILD_LUT_WGSL,
            GPU_STATISTICS_CLEAR_HISTOGRAM_WGSL, GPU_STATISTICS_REDUCE_HISTOGRAM_WGSL,
            GPU_WATERSHED_WGSL, HUE_ROTATE_WGSL, INTERPOLATE_WGSL,
            LENS_FLARE_MULTI_CONFIDENCE_WGSL, LENS_FLARE_MULTI_OCCLUDED_WGSL,
            LENS_FLARE_MULTI_WGSL, LENS_FLARE_OCCLUDED_WGSL, LENS_FLARE_WGSL, LEVELS_WGSL,
            LIFT_GAMMA_GAIN_WGSL, LUMINANCE_SOURCE_REDUCTION_WGSL, LUMINANCE_SOURCE_WGSL,
            LUT3D_WGSL, MORPHOLOGY_WGSL, PHASE_CORRELATION_CROSS_POWER_WGSL,
            PHASE_CORRELATION_LUMA_WGSL, ROLLING_SHUTTER_WGSL, SATURATION_WGSL, SHARPEN_WGSL,
            SOBEL_WGSL, TEMPORAL_BLEND_WGSL, TEMPORAL_DENOISE_WGSL, VIBRANCE_WGSL,
            WARP_AFFINE_WGSL, WARP_BILINEAR_TRANSLATION_WGSL, WARP_PROJECTIVE_WGSL,
            WARP_TRANSLATION_WGSL, WHITE_BALANCE_WGSL,
        };
    }
}

/// Typed graph effects and the extension points for custom effects.
pub mod effects {
    pub use fluxen_fx::*;
}

/// Backend-neutral graph, plan, executor, capability, and external-operation contracts.
///
/// This namespace includes typed tensor and external-inference declarations. They describe graph
/// dependencies only in the current G0 slice; constructing an [`ExternalInferencePass`] neither
/// loads an inference runtime nor submits GPU work.
///
/// This is a transitional alias for advanced graph and backend contracts. New code should import
/// logical graph types from [`crate::graph`] and backend extension types from [`crate::advanced`].
pub mod gpu {
    pub use fluxen_gpu::*;
}

/// Color metadata, profile transforms, professional color controls, and color effects.
pub mod color {
    pub use fluxen_algorithms::{
        BrightnessContrast, ColorConversion, ColorEffectError, ColorGrade, ColorGradeBuilder,
        ColorPrimaries, ColorProfile, ColorRange, ColorTransform, Curves, Exposure, Gamma,
        HueRotate, Levels, LiftGammaGain, Lut3d, Saturation, Sharpen, TransferFunction, Vibrance,
        WhiteBalance, brightness_contrast_rgba8, color_grade_rgba8, color_grade_with_lut_rgba8,
        exposure_rgba8, gamma_rgba8, hue_rotate_rgba8, levels_rgba8, lift_gamma_gain_rgba8,
        saturation_rgba8, vibrance_rgba8, white_balance_rgba8,
    };
    pub use fluxen_fx::{
        BrightnessContrastEffect, ColorGradeEffect, CurvesEffect, ExposureEffect, GammaEffect,
        HueRotateEffect, LevelsEffect, LiftGammaGainEffect, Lut3dEffect, SaturationEffect,
        SharpenEffect, VibranceEffect, WhiteBalanceEffect,
    };
}

/// Backend-neutral scientific imaging, segmentation, and measurement contracts.
#[cfg(feature = "scientific")]
pub mod scientific {
    pub use fluxen_core::scientific::{
        AffineTransform, Axis, AxisSet, AxisType, CoordinateTransform, PhysicalCalibration,
        ScalarType, ScientificDescriptorError, ScientificImageDesc, TensorDesc, TensorLayout, Unit,
    };
    pub use fluxen_science::{
        BinaryMask, BoundingBox, Centroid, ComponentConfig, Connectivity, ContourPoint,
        DistanceImage2d, DistanceMetric, DistanceTransformConfig, LabelId, LabelImage, MaskStorage,
        MeasurementUnit, MeasurementValue, ObjectContour, ProbabilityMap, RegionColumn, RegionId,
        RegionRecord, RegionTable, RegionTableSchema, ScienceError, connected_components,
        connected_components_with_config, distance_transform, distance_transform_with_config,
        fill_holes, object_contours,
    };

    /// Deterministic foreground-mask validation metrics in physical coordinates.
    pub mod metrics {
        pub use fluxen_science::metrics::{
            HausdorffDistance, MetricConfig, MetricError, SegmentationMetrics, boundary_f1, dice,
            evaluate, hausdorff, iou,
        };
    }

    /// Bounded calibrated translation-registration contracts.
    pub mod registration {
        pub use fluxen_science::registration::{
            RegistrationConfig, RegistrationError, RegistrationSpace, ScalarImage2d,
            TranslationRegistration, register_translation,
        };
    }

    /// Deterministic label/region object tracking contracts.
    pub mod tracking {
        pub use fluxen_science::tracking::{
            AssociationPolicy, TrackBirth, TrackDeath, TrackId, TrackLink, TrackObservation,
            TrackTable, TrackingConfig, TrackingError, track_frames,
        };
    }

    /// Three-dimensional binary volumes, components, and physical measurements.
    pub mod volume {
        pub use fluxen_science::volume::{
            VolumeConnectivity, VolumeError, VolumeLabelImage, VolumeMask, VolumeRegionRecord,
            VolumeRegionTable, connected_components_3d,
        };
    }
}

/// Backend-neutral multidimensional dataset, chunk scheduling, and label stitching contracts.
#[cfg(feature = "scientific")]
pub mod dataset {
    pub use fluxen_core::scientific::{
        Axis, AxisSet, AxisType, PhysicalCalibration, ScalarType, ScientificDescriptorError, Unit,
    };
    pub use fluxen_science::{
        Chunk, ChunkBounds, ChunkCoord, ChunkReader, ChunkRequest, ChunkScheduler, ChunkShape,
        ChunkWriter, DatasetDesc, DatasetError, InMemoryDataset, LabelStitchMetrics, LabelTile,
        SchedulerConfig, SchedulerMetrics, SpatialBounds, TileOverlap, canonicalize_label_tiles,
        canonicalize_label_tiles_with_metrics,
    };
}

/// Optional ONNX inference contracts and the CPU/staging runtime adapter.
#[cfg(feature = "onnx")]
pub mod inference {
    pub use fluxen_onnx::{
        CudaZeroCopyCertificate, CudaZeroCopyError, CudaZeroCopyRuntime, InferenceBuildError,
        InferenceError, InferenceNode, InferenceOpBuilder, InferenceOutputs, InferencePlacement,
        InferenceReport, OnnxExternalExecutor, OnnxModel, OutputLookupError, ProviderCapabilities,
        ProviderKind, ProviderPolicy, RuntimeConfig, Tensor, TensorBinding, TensorError,
        TensorLayout, TransferMetrics,
    };
}

/// Optional media transport, OpenEXR document, and scientific dataset contracts.
#[cfg(any(feature = "ffmpeg", feature = "ome-tiff", feature = "ome-zarr"))]
pub mod io {
    pub use fluxen_io::*;

    /// Bound the logical sample payload of one retained flat EXR template.
    ///
    /// The original decoded channels remain live during selection, color graph
    /// execution, RGB replacement and encoding. Zero passes selects the direct
    /// path. The estimate excludes metadata, codec scratch, caches and allocator
    /// or driver overhead. The caller supplies its own limit.
    ///
    /// Returns None on overflow, inconsistent header counts, zero dimensions
    /// or fewer than three channels.
    pub fn exr_template_payload_bytes(header: ExrReadHeader, passes: u64) -> Option<u64> {
        let pixels = u64::from(header.width).checked_mul(u64::from(header.height))?;
        let channels = u64::try_from(header.channels).ok()?;
        if pixels == 0
            || header.layers == 0
            || header.layers > header.channels
            || channels < 3
            || pixels.checked_mul(channels)? != header.samples
        {
            return None;
        }
        let document = header.samples.checked_mul(4)?;
        // Two packed planes cover selection plus upload, or the packed result
        // plus three deinterleaved channels. Encoding adds at most one document.
        let staging = pixels.checked_mul(32)?.max(document);
        let graph = if passes == 0 {
            0
        } else {
            crate::algorithms::rgba32f_branch_payload_bytes(header.width, header.height, 1, passes)?
        };
        document.checked_add(staging.max(graph))
    }
}

/// The concrete wgpu backend exposed through the facade.
#[cfg(feature = "wgpu")]
pub mod wgpu {
    pub use fluxen_wgpu::*;
}

/// The concrete native Metal backend exposed through the facade on macOS.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub mod metal {
    pub use fluxen_metal::*;
}

mod algorithm_nodes;
#[cfg(feature = "internal-candidate-tests")]
mod coarse_moments;
#[cfg(feature = "internal-candidate-tests")]
mod coarse_ncc_shadow;
mod compositing;
mod preview_cache;
#[cfg(all(test, feature = "wgpu", feature = "internal-candidate-tests"))]
mod tiled_ccl_candidate_tests;
#[cfg(feature = "wgpu")]
mod watershed_page_session;
pub use compositing::{
    FrameInterpolationNode, ImageToTensorNode, TemporalNode, TensorConversionError,
    TensorToImageNode,
};
#[cfg(feature = "wgpu")]
#[expect(
    dead_code,
    reason = "private preprocessing slice is exercised directly until worker integration lands"
)]
mod object_marker_out_of_core_pipeline;
#[cfg(feature = "wgpu")]
mod object_marker_out_of_core_session;
#[cfg(feature = "wgpu")]
mod session;
#[cfg(feature = "wgpu")]
pub use session::{
    BufferOutputPage, BufferOutputStreamEvent, GraphOutput, GraphOutputBatch, GraphOutputValue,
    GraphSession, GraphSessionInput, GraphSessionOutput, HostStagedProcessingError,
    KnownPayloadBudget, KnownPayloadBudgetCategory, KnownSessionPayloadEstimate,
    ObjectMarkerPagedOptions, ObjectMarkerPagedProgress, OutputReadbackRegion,
    OutputReadbackRegionError, ProcessedFrame, ProcessingSessionError, SessionCapability,
    TemporalConfigurationError, TemporalFrameReport, TemporalSessionOptions,
};

/// Advanced graph types that remain available without exposing implementation crate names.
///
/// This is the canonical low-level API for multi-input and custom GPU computation.
pub mod graph {
    pub use crate::algorithm_nodes::{
        AutoLevelsNode, DenseOpticalFlowNode, DenseOpticalFlowOutput, EqualizationNode, FftNode,
        FlareSourceExtractionNode, FlareVisibilityNode, GpuEqualizationGraphOutput,
        GpuHistogramGraphOutput, HistogramNode, MultifocusError, MultifocusNode, MultifocusOutput,
        MultifocusRegistration, ObjectMarkerCleanupShape, ObjectMarkerComponentSolver,
        ObjectMarkerConfig, ObjectMarkerError, ObjectMarkerMaskSource, ObjectMarkerNode,
        ObjectMarkerOutput, ObjectMarkerWatershedInputs, PanoramaNode, PanoramaNodeOutput,
        PhaseCorrelationNode, RollingShutterNode, StabilizationNode, TemporalBlendNode,
        TemporalDenoiseNode, UnaryAlgorithmNode, UnaryGraphOperation, WatershedNode,
        WatershedOutput,
    };
    #[cfg(feature = "internal-candidate-tests")]
    pub use crate::coarse_moments::{
        CoarseMomentsBatch, CoarseMomentsError, CoarseMomentsReference, CoarseMomentsRow,
    };
    #[cfg(feature = "internal-candidate-tests")]
    pub use crate::coarse_ncc_shadow::{
        CoarseCandidate, CoarseNcc, CoarseNccBatch, CoarseNccError, CoarseNccRow, CoarseReference,
    };
    pub use crate::compositing::{
        AffineWarpNode, BilinearWarpNode, BlendNode, BloomNode, BlurNode, BrightnessContrastNode,
        ColorConversionNode, ColorGradeNode, CurvesNode, DeflickerNode, EffectChainNode,
        ExposureNode, FrameInterpolationNode, GammaNode, GlowNode, HueRotateNode,
        ImageToTensorNode, LevelsNode, LiftGammaGainNode, Lut3dNode, MorphologyNode,
        OpticalFlareNode, ProjectiveWarpNode, SaturationNode, ShaderNode, SharpenNode, ShuffleNode,
        SobelNode, TemporalNode, TensorConversionError, TensorToImageNode, TextureCopyNode,
        UnaryEffectNode, UnaryNode, VibranceNode, WarpNode, WhiteBalanceNode,
    };
    #[cfg(feature = "wgpu")]
    pub use crate::object_marker_out_of_core_session::{
        ObjectMarkerOutOfCoreBudgetKind, ObjectMarkerOutOfCoreEvent, ObjectMarkerOutOfCoreOptions,
        ObjectMarkerOutOfCorePageSource, ObjectMarkerOutOfCorePayloadEstimate,
        ObjectMarkerOutOfCorePhase, ObjectMarkerOutOfCoreResourceBudget,
        ObjectMarkerOutOfCoreResultSink, ObjectMarkerOutOfCoreSessionError,
        ObjectMarkerWatershedPageShape,
    };
    pub use crate::preview_cache::GraphPreviewCache;
    #[cfg(feature = "wgpu")]
    pub use crate::session::{
        BufferOutputPage, BufferOutputStreamEvent, GraphAdapterIdentity, GraphOutput,
        GraphOutputBatch, GraphOutputValue, GraphPreviewGeometry, GraphPreviewGeometryError,
        GraphPreviewRequest, GraphSession, GraphSessionInput, GraphSessionOutput,
        HostStagedProcessingError, KnownPayloadBudget, KnownPayloadBudgetCategory,
        KnownSessionPayloadEstimate, ObjectMarkerPagedOptions, ObjectMarkerPagedProgress,
        OutputReadbackRegion, OutputReadbackRegionError, ProcessedFrame, ProcessingSessionError,
        SessionCapability, TemporalConfigurationError, TemporalFrameReport, TemporalSessionOptions,
    };
    #[cfg(feature = "wgpu")]
    pub use crate::watershed_page_session::ObjectWatershedPagedSessionError;
    pub use crate::{
        Roi, RoiError, ScalarType, TensorLayout, TileCoord, TileError, TileGrid, TileGridError,
        TileIter, TileWindow,
    };
    pub use fluxen_algorithms::BlendMaskFit;
    pub use fluxen_algorithms::{StatisticsGpuError, StatisticsGraphError};
    pub use fluxen_gpu::{
        Access, AllocationAliasDecision, AllocationAliasError, AllocationCapabilities,
        AllocationCapability, AllocationCapabilityUnavailable, AllocationClass,
        AllocationInspection, AllocationPlan, AllocationReport, AllocationResource,
        AllocationReuseLevel, AllocationSlot, AllocationSlotId, AutoTilePolicy,
        AutoTilePolicyError, Backend, BackendApi, BackendCapabilities, BorderPolicy, BufferBinding,
        BufferComputePass, BufferDesc, BufferId, BufferResource, BufferUsage, ComputePass,
        DeviceIdentity, ExecutionReport, ExecutionSegment, ExecutionSelection,
        ExecutionSelectionError, Executor, ExternalExecutionState, ExternalInferencePass,
        ExternalOperationIdentity, ExternalPassExecutor, ExternalResourceLease,
        ExternalTensorBinding, FusionBarrier, FusionCandidate, FusionExecutionReport,
        FusionExplanation, FusionReport, GraphBindingError, GraphError, GraphInputs, GraphNode,
        GraphOutputs, GraphParameterDescriptor, GraphParameterError, GraphParameterId,
        GraphParameterSlot, GraphParameterSnapshot, GraphParameterType, GraphParameterUpdate,
        GraphParameterValue, HostStagedExecution, HostTensorPayload, HostTensorPayloadError,
        IndirectBufferComputePass, IndirectDispatch, InferencePlacement, InputBinding,
        InputResource, KnownPayloadEstimate, KnownPayloadEstimateError, MixedComputePass,
        NamedPlane, NamedPlaneSet, OptimizationReport, OutputBinding, OutputBindingError,
        OutputResource, Pass, PassId, PlanStep, PlanSteps, PlaneSetError, PointwiseAlphaBehavior,
        PointwiseEvaluationError, PointwiseFusionError, PointwiseNumericDomain, PointwiseOperation,
        PointwisePrecision, PointwiseSemantics, ProviderExecutionReport, ProviderKind,
        ProviderPolicy, RenderGraph, RenderPlan, ReportUnavailable, ReportValue,
        ResourceAllocation, ResourceLifetime, RuntimeRepeatRegion, SegmentedEvent,
        SegmentedExecution, SegmentedExecutionError, SegmentedExecutionReport, SegmentedExecutor,
        ShaderId, StepId, SubmissionStatus, TensorConversionExecution,
        TensorConversionExecutionError, TensorConversionKind, TensorConversionPass,
        TensorConversionPlacement, TensorDescriptor, TensorDescriptorError, TensorDimension,
        TensorId, TensorMemory, TensorResource, TensorShape, TextureAllocationInspection,
        TextureId, TextureLifetime, TextureResource, TileDispatch, TileExecutionError,
        TileExecutionPlan, TileExecutionReport, TileLoweringError, TilePass, TilePassCompatibility,
        TilePassRejection, TilePlanError, TileShape,
    };
    #[cfg(feature = "onnx")]
    pub use fluxen_onnx::{CudaZeroCopyCertificate, CudaZeroCopyError, CudaZeroCopyRuntime};
}

/// Advanced extension contracts used to implement custom graph runtimes and backend integrations.
///
/// Most applications should use [`graph`] and `GraphSession` (with the `wgpu` feature). These types remain public so
/// custom runtimes can integrate without depending on workspace implementation crates.
pub mod advanced {
    pub use crate::Executor;
    pub use fluxen_fx::{EffectChain, EffectContext, EffectError, EffectNode};
    pub use fluxen_gpu::{HostStagedExecutionWithBridge, HostTensorBridge};

    #[cfg(feature = "wgpu")]
    pub use crate::{GraphSession, ProcessingSessionError};
}

/// Deterministic backend utilities for testing custom effects and graph contracts.
pub mod testing {
    pub use fluxen_gpu::{
        TraceBackend, TraceEncoder, TraceError, TraceEvent, TraceExternalExecutor, TraceSubmission,
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn facade_exposes_the_library_vertical_slice() {
        let config = GaussianBlur::new(2, 1.0).unwrap();
        let mut effects = advanced::EffectChain::new();
        effects.push(GaussianBlurEffect::new(config));
        effects.push(SobelEffect);
        assert_eq!(effects.len(), 2);
        assert_eq!(
            TextureDesc::rgba8_2d(16, 8, TextureUsage::SAMPLED)
                .extent
                .width,
            16
        );

        let capabilities = testing::TraceBackend::new().capabilities();
        assert!(capabilities.supports_format(PixelFormat::Rgba16Float));
    }
}
