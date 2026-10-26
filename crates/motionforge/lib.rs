//! Public MotionForge API.
//!
//! This is the only crate application code should depend on. The workspace crates that power
//! this facade are implementation details and may be reorganized without changing the public
//! import path.

pub use motionforge_algorithms::{
    AdaptiveThreshold, AffineWarp, AutoLevelsConfig, BilinearTranslationWarp,
    BinaryMorphologyConfig, BinaryWatershedLabel, BinaryWatershedOptions, BinaryWatershedResult,
    Blend, BlendError, BlendMode, BlurError, BrightnessContrast, ClassicError, ColorConversion,
    ColorEffectError, ColorGrade, ColorGradeBuilder, ColorPrimaries, ColorProfile, ColorRange,
    ColorTransform, Complex32, CropRect, Curves, Deflicker, DenseMotionField, DenseMotionVector,
    DenseOpticalFlow, Exposure, Fft2d, FlareAnimation, FlareColor, FlareElement, FlareElementId,
    FlareElementSpec, FlareError, FlareFlickerMode, FlareFrame, FlareOcclusion,
    FlareOcclusionChannel, FlareOutput, FlareSource, FlareSourceSet, FlipAxis, FrameInterpolation,
    Gamma, GaussianBlur, GpuStatisticsGraphBuilder, GpuStatisticsPlan, GpuWatershedConfig,
    GpuWatershedError, GpuWatershedReport, GpuWatershedTiePolicy, GrayscaleMorphologyConfig,
    Histogram, HistogramAlphaPolicy, HistogramConfig, HistogramDomain, HistogramRange, HueRotate,
    LensFlare, Levels, LiftGammaGain, LuminanceSourceExtraction, LuminanceTracker,
    LuminanceTracking, Lut3d, MorphologyAlphaPolicy, MorphologyChannelPolicy, MorphologyConfig,
    MorphologyError, MorphologyRadius, MotionError, MotionSequenceError, MotionVector,
    OutOfRangePolicy, PercentileRange, PhaseCorrelation, ProjectiveWarp, PseudocolorPalette,
    QuarterTurn, ResizeFilter, RollingShutterCorrection, Saturation, Sharpen, Sobel, SobelError,
    SourceConfidenceReduction, StabilizationConfig, StabilizationCrop, StabilizationTransform,
    StatisticsError, TemporalBlend, TemporalDenoise, TemporalError, TrackedFlareSource,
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
pub use motionforge_core::{
    AllocationError, AlphaMode, BorderPolicy, BufferDesc, BufferError, BufferRange,
    BufferRangeError, BufferUsage, CancellationToken, ChannelRole, ColorMetadata, ColorSpace,
    ConfidenceFieldDesc, DescriptorError, DiscontinuityPolicy, Extent, FrameContinuity, FrameDesc,
    FrameHistory, FrameTimeline, HistoryError, ImageBuffer, ImageDesc, ImageKind, MemoryBudget,
    MotionFieldDesc, MotionVectorConvention, MotionVectorUnits, PixelFormat, Progress,
    ProgressReporter, ResourceDimension, Roi, RoiError, TemporalFrameAction, TemporalRequirements,
    TemporalScheduleError, TemporalScheduler, TextureDesc, TextureUsage, TileCoord, TileError,
    TileGrid, TileGridError, TileIter, TileShape, TileWindow, TimelineError, Timestamp,
};
pub use motionforge_fx::{
    AffineWarpEffect, BilinearTranslationWarpEffect, BlendEffect, BrightnessContrastEffect,
    ColorGradeEffect, CurvesEffect, DeflickerEffect, DispatchShape, EffectChain, EffectContext,
    EffectError, EffectNode, ExposureEffect, FlareOcclusionBinding, FlareSourceConfidenceBinding,
    FrameInterpolationEffect, GammaEffect, GaussianBlurEffect, HueRotateEffect, LensFlareEffect,
    LevelsEffect, LiftGammaGainEffect, Lut3dEffect, ProjectiveWarpEffect, RollingShutterEffect,
    SaturationEffect, ShaderEffect, ShaderPass, SharpenEffect, SobelEffect, StabilizationEffect,
    TemporalBlendEffect, TemporalDenoiseEffect, TranslationWarpEffect, VibranceEffect,
};
pub use motionforge_gpu::{
    Access, Backend, BackendCapabilities, BufferBinding, BufferComputePass, BufferId,
    BufferResource, ComputePass, Executor, FusionCandidate, FusionReport, GraphError,
    MixedComputePass, OptimizationReport, Pass, PassId, RenderGraph, RenderPlan, ShaderId,
    SubmissionStatus, TextureId, TextureResource, TileExecutionPlan, TileLoweringError,
};
#[cfg(feature = "ffmpeg")]
pub use motionforge_io::{
    CachePaths, CacheReader, CachingFrameStream, Error, FrameDecoder, FrameEnvelope, FramePayload,
    FrameRate, FrameRateSpec, FrameSequence, FrameSink, FrameStream, FrameWriter, Input, Output,
    PackedImage, PixelFormat as IoPixelFormat, Result, SequenceFormat, TimeBase, TimelineStream,
    VideoCodec, VideoPacketWriter,
};
#[cfg(feature = "ffmpeg")]
pub use motionforge_io::{
    DeepImageChannel, DeepImageLayer, ExrBlock, ExrCapabilities, ExrFeaturePolicy, ExrLayout,
    ExrPartSpec, ExrSampleType, ImageChannel, ImageDocument, ImageLayer, ImageMetadata, ImagePart,
    ImagePlane, MultipartImageDocument, PlaneSelection,
};
#[cfg(all(feature = "metal", target_os = "macos"))]
pub use motionforge_metal::{MetalBackend, MetalEncoder, MetalError, MetalSubmission};
#[cfg(feature = "wgpu")]
pub use motionforge_wgpu::{
    BufferReadback, BufferReadbackTicket, GpuHistory, GpuTemporalSession, ReadbackTicket,
    StorageBuffer, StorageBufferAccess, StorageBufferBinding, StorageBufferDescriptor,
    StorageBufferUsage, StorageComputePass, TemporalSessionError, WgpuBackend, WgpuBackendError,
    WgpuEncoder, WgpuStorageCapabilities, WgpuSubmission,
};

#[cfg(feature = "wgpu")]
pub use pipeline::{FrameProcessor, Pipeline, PipelineError, WgpuPipeline, WgpuProcessor};

/// The small set of types commonly needed to construct and execute a pipeline.
///
/// Domain-specific algorithms and effects intentionally stay out of this module. Import them
/// from [`algorithms`], [`effects`], or [`color`] so adding a new feature does not silently change
/// every wildcard prelude import.
pub mod prelude {
    pub use crate::{
        Access, AlphaMode, Backend, BufferDesc, BufferRange, BufferUsage, ColorMetadata,
        ColorSpace, EffectChain, EffectContext, EffectError, EffectNode, Executor, Extent,
        FrameDesc, GraphError, ImageBuffer, ImageDesc, ImageKind, Pass, PixelFormat, RenderGraph,
        RenderPlan, ResourceDimension, ShaderEffect, ShaderId, SubmissionStatus, TextureDesc,
        TextureId, TextureResource, TextureUsage, Timestamp,
    };

    #[cfg(feature = "wgpu")]
    pub use crate::{Pipeline, PipelineError, WgpuPipeline, WgpuProcessor};

    #[cfg(feature = "ffmpeg")]
    pub use crate::{FrameEnvelope, FramePayload, FrameStream, PackedImage, Result};
}

/// Backend-neutral CPU image buffers for callers that supply frames themselves.
pub mod frame {
    pub use motionforge_core::{BufferError, ImageBuffer};
}

/// High-level effect composition and frame processing.
#[cfg(feature = "wgpu")]
pub mod pipeline;

/// Backend-independent image algorithms and their deterministic reference contracts.
///
/// The module is the canonical home for algorithm configuration types, CPU reference helpers,
/// graph builders, and the checked-in shader sources used by portable effects.
pub mod algorithms {
    pub use motionforge_algorithms::*;

    /// Checked-in WGSL sources for custom effects and backend validation.
    pub mod shaders {
        pub use motionforge_algorithms::{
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
            LUT3D_WGSL, PHASE_CORRELATION_CROSS_POWER_WGSL, PHASE_CORRELATION_LUMA_WGSL,
            ROLLING_SHUTTER_WGSL, SATURATION_WGSL, SHARPEN_WGSL, SOBEL_WGSL, TEMPORAL_BLEND_WGSL,
            TEMPORAL_DENOISE_WGSL, VIBRANCE_WGSL, WARP_AFFINE_WGSL, WARP_BILINEAR_TRANSLATION_WGSL,
            WARP_PROJECTIVE_WGSL, WARP_TRANSLATION_WGSL, WHITE_BALANCE_WGSL,
        };
    }
}

/// Typed graph effects and the extension points for custom effects.
pub mod effects {
    pub use motionforge_fx::*;
}

/// Backend-neutral graph, plan, executor, and capability contracts.
pub mod gpu {
    pub use motionforge_gpu::*;
}

/// Color metadata, profile transforms, professional color controls, and color effects.
pub mod color {
    pub use motionforge_algorithms::{
        BrightnessContrast, ColorConversion, ColorEffectError, ColorGrade, ColorGradeBuilder,
        ColorPrimaries, ColorProfile, ColorRange, ColorTransform, Curves, Exposure, Gamma,
        HueRotate, Levels, LiftGammaGain, Lut3d, Saturation, Sharpen, TransferFunction, Vibrance,
        WhiteBalance, brightness_contrast_rgba8, color_grade_rgba8, color_grade_with_lut_rgba8,
        exposure_rgba8, gamma_rgba8, hue_rotate_rgba8, levels_rgba8, lift_gamma_gain_rgba8,
        saturation_rgba8, vibrance_rgba8, white_balance_rgba8,
    };
    pub use motionforge_fx::{
        BrightnessContrastEffect, ColorGradeEffect, CurvesEffect, ExposureEffect, GammaEffect,
        HueRotateEffect, LevelsEffect, LiftGammaGainEffect, Lut3dEffect, SaturationEffect,
        SharpenEffect, VibranceEffect, WhiteBalanceEffect,
    };
}

/// Optional FFmpeg-backed media transport and OpenEXR document contracts.
#[cfg(feature = "ffmpeg")]
pub mod io {
    pub use motionforge_io::*;
}

/// The concrete wgpu backend exposed through the facade.
#[cfg(feature = "wgpu")]
pub mod wgpu {
    pub use motionforge_wgpu::*;
}

/// The concrete native Metal backend exposed through the facade on macOS.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub mod metal {
    pub use motionforge_metal::*;
}

#[cfg(feature = "wgpu")]
mod session;
#[cfg(feature = "wgpu")]
pub use session::{ProcessedFrame, ProcessingSessionError, WgpuProcessingSession};

/// Advanced graph types that remain available without exposing implementation crate names.
pub mod graph {
    pub use motionforge_gpu::{
        Access, Backend, ComputePass, Executor, GraphError, MixedComputePass, OptimizationReport,
        Pass, PassId, RenderGraph, RenderPlan, ShaderId, SubmissionStatus, TextureId,
        TextureResource,
    };
}

/// Deterministic backend utilities for testing custom effects and graph contracts.
pub mod testing {
    pub use motionforge_gpu::{
        TraceBackend, TraceEncoder, TraceError, TraceEvent, TraceSubmission,
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn facade_exposes_the_library_vertical_slice() {
        let config = GaussianBlur::new(2, 1.0).unwrap();
        let mut effects = EffectChain::new();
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
