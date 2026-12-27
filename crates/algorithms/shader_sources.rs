//! Stable public shader sources backed by checked-in WGSL assets.

/// WGSL shader for RGBA channel routing from one input image.
pub const SHUFFLE_WGSL: &str = include_str!("shaders/shuffle_wgsl.wgsl");

/// WGSL shader for RGBA channel routing from two input images.
pub const SHUFFLE_DUAL_WGSL: &str = include_str!("shaders/shuffle_dual_wgsl.wgsl");

/// WGSL source for a two-input temporal accumulation pass.
pub const TEMPORAL_BLEND_WGSL: &str = include_str!("shaders/temporal_blend_wgsl.wgsl");

/// WGSL source for thresholded temporal denoise.
pub const TEMPORAL_DENOISE_WGSL: &str = include_str!("shaders/temporal_denoise_wgsl.wgsl");

/// WGSL source for linear two-frame interpolation.
pub const INTERPOLATE_WGSL: &str = include_str!("shaders/interpolate_wgsl.wgsl");

/// WGSL source for a two-input alpha-safe layer blend.
pub const BLEND_WGSL: &str = include_str!("shaders/blend_wgsl.wgsl");

/// WGSL source for applying an alpha mask to a layer before compositing.
pub const APPLY_MASK_WGSL: &str = include_str!("shaders/apply_mask_wgsl.wgsl");

/// WGSL source for an explicit sRGB/linear and alpha-mode conversion.
pub const COLOR_CONVERSION_WGSL: &str = concat!(
    include_str!("shaders/transfer_functions.wgsl"),
    include_str!("shaders/color_conversion_wgsl.wgsl"),
);

/// WGSL source for the levels adjustment pass.
pub const LEVELS_WGSL: &str = include_str!("shaders/levels_wgsl.wgsl");

/// WGSL implementation of fixed-anchor RGB tone curves.
pub const CURVES_WGSL: &str = include_str!("shaders/curves_wgsl.wgsl");

/// WGSL implementation of a three-by-three unsharp mask.
pub const SHARPEN_WGSL: &str = include_str!("shaders/sharpen_wgsl.wgsl");

/// WGSL source for the exposure adjustment pass.
pub const EXPOSURE_WGSL: &str = include_str!("shaders/exposure_wgsl.wgsl");

/// WGSL source for the brightness and contrast adjustment pass.
pub const BRIGHTNESS_CONTRAST_WGSL: &str = include_str!("shaders/brightness_contrast_wgsl.wgsl");

/// WGSL source for standalone gamma adjustment.
pub const GAMMA_WGSL: &str = include_str!("shaders/gamma_wgsl.wgsl");

/// WGSL source for temperature and tint white-balance correction.
pub const WHITE_BALANCE_WGSL: &str = include_str!("shaders/white_balance_wgsl.wgsl");

/// WGSL source for three-way lift, gamma, and gain grading.
pub const LIFT_GAMMA_GAIN_WGSL: &str = include_str!("shaders/lift_gamma_gain_wgsl.wgsl");

/// WGSL source for luma-preserving saturation adjustment.
pub const SATURATION_WGSL: &str = include_str!("shaders/saturation_wgsl.wgsl");

/// WGSL source for adaptive vibrance adjustment.
pub const VIBRANCE_WGSL: &str = include_str!("shaders/vibrance_wgsl.wgsl");

/// WGSL source for hue rotation around the neutral axis.
pub const HUE_ROTATE_WGSL: &str = include_str!("shaders/hue_rotate_wgsl.wgsl");

/// WGSL source for a single-pass professional color grade.
pub const COLOR_GRADE_WGSL: &str = include_str!("shaders/color_grade_wgsl.wgsl");

/// WGSL source for an automatically fused color chain that preserves RGBA8 stage quantization.
pub const COLOR_GRADE_CHAIN_WGSL: &str = include_str!("shaders/color_grade_chain_wgsl.wgsl");

/// WGSL source for a fused color grade followed by a sampled 3D LUT.
pub const COLOR_GRADE_LUT_WGSL: &str = include_str!("shaders/color_grade_lut_wgsl.wgsl");

/// WGSL source for applying a sampled 3D LUT to a 2D RGBA8 image.
pub const LUT3D_WGSL: &str = concat!(
    include_str!("shaders/transfer_functions.wgsl"),
    include_str!("shaders/lut3d_wgsl.wgsl"),
);

/// WGSL implementation of [`AffineWarp`](crate::AffineWarp).
pub const WARP_AFFINE_WGSL: &str = include_str!("shaders/warp_affine_wgsl.wgsl");

/// WGSL implementation of [`ProjectiveWarp`](crate::ProjectiveWarp).
pub const WARP_PROJECTIVE_WGSL: &str = include_str!("shaders/warp_projective_wgsl.wgsl");

/// WGSL implementation of [`TranslationWarp`](crate::TranslationWarp).
pub const WARP_TRANSLATION_WGSL: &str = include_str!("shaders/warp_translation_wgsl.wgsl");

/// WGSL implementation of [`RollingShutterCorrection`](crate::RollingShutterCorrection).
pub const ROLLING_SHUTTER_WGSL: &str = include_str!("shaders/rolling_shutter_wgsl.wgsl");

/// Shader source for the Sobel gradient pass.
pub const SOBEL_WGSL: &str = include_str!("shaders/sobel_wgsl.wgsl");

/// Shader source for the horizontal Gaussian pass.
pub const GAUSSIAN_HORIZONTAL_WGSL: &str = include_str!("shaders/gaussian_horizontal_wgsl.wgsl");

/// Shader source for the vertical Gaussian pass.
pub const GAUSSIAN_VERTICAL_WGSL: &str = include_str!("shaders/gaussian_vertical_wgsl.wgsl");

/// WGSL source for the tile-coordinate horizontal Gaussian pass.
pub const GAUSSIAN_HORIZONTAL_TILED_WGSL: &str =
    include_str!("shaders/gaussian_horizontal_tiled_wgsl.wgsl");

/// WGSL source for the tile-coordinate vertical Gaussian pass.
pub const GAUSSIAN_VERTICAL_TILED_WGSL: &str =
    include_str!("shaders/gaussian_vertical_tiled_wgsl.wgsl");

/// WGSL implementation of binary/grayscale RGBA8 dilation and erosion.
pub const MORPHOLOGY_WGSL: &str = include_str!("shaders/morphology_wgsl.wgsl");

/// WGSL implementation of morphology subtraction and input projection transforms.
pub const MORPHOLOGY_ARITHMETIC_WGSL: &str =
    include_str!("shaders/morphology_arithmetic_wgsl.wgsl");

/// WGSL implementation of one radix-2 FFT stage over rows or columns.
pub const FFT_STAGE_WGSL: &str = include_str!("shaders/fft_stage_wgsl.wgsl");

/// WGSL implementation of the bit-reversal permutation used by radix-2 FFT stages.
pub const FFT_BIT_REVERSE_WGSL: &str = include_str!("shaders/fft_bit_reverse_wgsl.wgsl");

/// WGSL conversion from normalized RGBA input to a complex luminance texture.
pub const PHASE_CORRELATION_LUMA_WGSL: &str =
    include_str!("shaders/phase_correlation_luma_wgsl.wgsl");

/// WGSL normalized cross-power spectrum for two complex spectra.
pub const PHASE_CORRELATION_CROSS_POWER_WGSL: &str =
    include_str!("shaders/phase_correlation_cross_power_wgsl.wgsl");

/// WGSL Lucas–Kanade dense-flow pass over two RGBA8 frames.
pub const DENSE_OPTICAL_FLOW_WGSL: &str = include_str!("shaders/dense_optical_flow_wgsl.wgsl");

/// WGSL horizontal accumulation of the primary Lucas–Kanade structure-tensor moments.
pub const DENSE_OPTICAL_FLOW_HORIZONTAL_PRIMARY_WGSL: &str =
    include_str!("shaders/dense_optical_flow_horizontal_primary_wgsl.wgsl");

/// WGSL horizontal accumulation of the secondary Lucas–Kanade structure-tensor moments.
pub const DENSE_OPTICAL_FLOW_HORIZONTAL_SECONDARY_WGSL: &str =
    include_str!("shaders/dense_optical_flow_horizontal_secondary_wgsl.wgsl");

/// WGSL vertical accumulation and solve for the Lucas–Kanade structure tensor.
pub const DENSE_OPTICAL_FLOW_VERTICAL_SOLVE_WGSL: &str =
    include_str!("shaders/dense_optical_flow_vertical_solve_wgsl.wgsl");

/// WGSL threshold conversion for normalized floating-point Object Marker inputs.
pub const OBJECT_MARKER_THRESHOLD_FLOAT_WGSL: &str =
    include_str!("shaders/object_marker_threshold_float.wgsl");

/// WGSL threshold conversion for unsigned 16-bit integer Object Marker inputs.
pub const OBJECT_MARKER_THRESHOLD_UINT_WGSL: &str =
    include_str!("shaders/object_marker_threshold_uint.wgsl");

/// WGSL implementation of bounded page-local Object Marker contour edge emission.
pub const OBJECT_CONTOUR_PAGE_EDGES_WGSL: &str =
    include_str!("shaders/object_contour_page_edges.wgsl");

/// WGSL implementation of [`BilinearTranslationWarp`](crate::BilinearTranslationWarp).
pub const WARP_BILINEAR_TRANSLATION_WGSL: &str =
    include_str!("shaders/warp_bilinear_translation_wgsl.wgsl");

/// WGSL implementation of the first procedural lens-flare glow and halo slice.
pub const LENS_FLARE_WGSL: &str = concat!(
    include_str!("shaders/lens_flare_glow_common.wgsl"),
    include_str!("shaders/lens_flare_wgsl.wgsl"),
);

/// WGSL lens-flare renderer for one static, unoccluded Glow element.
pub const LENS_FLARE_GLOW_WGSL: &str = concat!(
    include_str!("shaders/lens_flare_glow_common.wgsl"),
    include_str!("shaders/lens_flare_glow_wgsl.wgsl"),
);

/// WGSL lens-flare renderer with an external RGBA8 occlusion matte at binding three.
pub const LENS_FLARE_OCCLUDED_WGSL: &str = include_str!("shaders/lens_flare_occluded_wgsl.wgsl");

/// WGSL lens-flare renderer for up to eight independent source points in one dispatch.
pub const LENS_FLARE_MULTI_WGSL: &str = include_str!("shaders/lens_flare_multi_wgsl.wgsl");

/// WGSL lens-flare renderer for multiple sources with a graph-local RGBA8 matte.
pub const LENS_FLARE_MULTI_OCCLUDED_WGSL: &str =
    include_str!("shaders/lens_flare_multi_occluded_wgsl.wgsl");

/// WGSL lens-flare renderer for multiple sources with reduced source visibility values.
pub const LENS_FLARE_MULTI_CONFIDENCE_WGSL: &str =
    include_str!("shaders/lens_flare_multi_confidence_wgsl.wgsl");

/// WGSL conversion from RGBA8 input to luminance and source confidence channels.
pub const LUMINANCE_SOURCE_WGSL: &str = include_str!("shaders/luminance_source_wgsl.wgsl");

/// WGSL reduction from a confidence map to one visibility value per flare source.
pub const LUMINANCE_SOURCE_REDUCTION_WGSL: &str =
    include_str!("shaders/luminance_source_reduction_wgsl.wgsl");

/// WGSL source for a storage-only RGBA8 brightness histogram.
pub const GPU_RGBA8_HISTOGRAM_STORAGE_WGSL: &str =
    include_str!("shaders/gpu_rgba8_histogram_storage.wgsl");
