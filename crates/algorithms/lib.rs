//! Reusable image algorithms and shader assets for Fluxen.
//!
//! Algorithms describe work using backend-neutral Fluxen resources. They do not own a GPU
//! device or submit commands. Many also provide a deterministic host reference for validation.
//! Application code normally accesses these APIs through `fluxen::algorithms`.

use fluxen_core::{
    AlphaMode, BorderPolicy, BufferDesc, BufferUsage, ColorMetadata, ColorSpace, Extent, ImageDesc,
    MotionFieldDesc, MotionVectorConvention, PixelFormat, ResourceDimension, TextureDesc,
    TextureUsage, TileGrid, TileGridError, TileShape,
};
use fluxen_gpu::{
    Access, BufferBinding, BufferId, ComputePass, GraphError, MixedComputePass, RenderGraph,
    ShaderId, TextureId,
};

pub mod analysis;
pub mod animation;
mod blend;
mod bloom;
mod blur;
pub mod calibration;
mod classic;
mod color;
mod color_management;
mod dusk;
pub mod expression;
mod flare;
mod flare_tracking;
mod float_image;
mod glow;
mod gpu_statistics;
mod gpu_watershed;
mod matte;
mod morphology;
mod multifocus;
mod object_contour_page;
mod object_contour_stream;
mod object_distance_out_of_core;
mod object_marker;
mod object_marker_out_of_core;
mod object_mask_out_of_core;
mod object_peaks_out_of_core;
#[cfg(feature = "internal-candidate-tests")]
mod object_watershed_tile_local;
#[cfg(feature = "internal-candidate-tests")]
mod object_watershed_worklist;
mod panorama;
mod planar;
mod projective;
mod raster_mapping;
pub mod scene;
mod scratch_io;
mod shuffle;
mod similarity_registration;
mod statistics;
pub mod tracking;
pub mod viewer;

pub use blend::*;
pub use bloom::{Bloom, BloomError};
pub use blur::*;
pub use classic::*;
pub use color::*;
pub use color_management::*;
pub use dusk::dusk_rgba8_v1;
pub use flare::*;
pub use flare_tracking::*;
pub use float_image::{
    FloatExposure, FloatGrade, FloatImageError, FloatOver, FloatPlanarPin,
    rgba32f_branch_payload_bytes,
};
pub use glow::{Glow, GlowError, GlowMode};
pub use gpu_statistics::*;
pub use gpu_watershed::*;
pub use matte::{Keyer, MatteError, Roto};
pub use morphology::*;
pub use multifocus::*;
pub use object_contour_page::*;
pub use object_contour_stream::*;
pub use object_distance_out_of_core::*;
pub use object_marker::{
    GaussianAdaptiveThreshold, GpuContourDecodeError, GpuContourPoint, GpuContourRing,
    GpuObjectContourEdges, HslThreshold, MAX_OBJECT_GRAPH_ITERATIONS, ObjectMaskChannel,
    ObjectThresholdError, add_object_boundary_to_graph,
    add_object_components_pointer_jump_to_graph,
    add_object_components_pointer_jump_until_converged_to_graph, add_object_components_to_graph,
    add_object_components_until_converged_to_graph, add_object_contour_edges_to_graph,
    add_object_distance_to_graph, add_object_fill_holes_to_graph, add_object_input_mask_to_graph,
    add_object_label_contour_edges_from_labels_to_graph,
    add_object_label_contour_edges_sparse_slots_to_graph, add_object_label_contour_edges_to_graph,
    add_object_marker_fallback_to_graph, add_object_peaks_from_blurred_distance_to_graph,
    add_object_peaks_to_graph, add_object_watershed_jacobi_page_to_graph,
    add_object_watershed_to_graph, add_object_watershed_to_graph_until_converged,
    add_object_watershed_to_graph_until_converged_with_submission_group,
};
pub use object_marker::{
    ObjectComponentsTiled, ObjectComponentsTiledError, add_object_components_tiled_to_graph,
};
#[cfg(feature = "internal-candidate-tests")]
pub use object_marker::{
    add_object_label_contour_edges_compacted_for_capacity_to_graph,
    add_object_watershed_frontier_page_to_graph,
    add_object_watershed_to_graph_until_converged_with_temporal_block,
    add_object_watershed_to_graph_with_temporal_block,
};
pub use object_marker_out_of_core::*;
pub use object_mask_out_of_core::*;
pub use object_peaks_out_of_core::*;
#[cfg(feature = "internal-candidate-tests")]
pub use object_watershed_tile_local::{
    ObjectWatershedTileCertificateError, ObjectWatershedTileIndependenceCertificate,
    add_object_watershed_to_graph_until_converged_for_independent_tiles,
    certify_independent_watershed_tiles,
};
#[cfg(feature = "internal-candidate-tests")]
pub use object_watershed_worklist::{
    add_object_watershed_worklist_to_graph_until_converged,
    add_object_watershed_worklist_to_graph_until_converged_with_submission_group,
};
pub use panorama::*;
pub use planar::{
    CenterFitError, PlanarCenters, PlanarDirection, PlanarFit, PlanarFitError, PlanarPair,
    PlanarResidual,
};
pub use raster_mapping::RasterMapping;
pub use scratch_io::{CountedScratchIo, ScratchIoByteCounts};
pub use shuffle::{ChannelShuffle, RgbaChannel, ShuffleError, ShuffleSource};
pub use similarity_registration::*;
pub use statistics::*;

mod shader_sources;
pub use shader_sources::*;

/// A two-dimensional motion vector in pixel coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MotionVector {
    /// Horizontal displacement in pixels per frame.
    pub dx: i32,
    /// Vertical displacement in pixels per frame.
    pub dy: i32,
}

/// A subpixel dense motion sample with an independently normalized confidence value.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DenseMotionVector {
    /// Horizontal displacement in pixels per frame.
    pub dx: f32,
    /// Vertical displacement in pixels per frame.
    pub dy: f32,
    /// Confidence in the local estimate, normalized to `[0, 1]`.
    pub confidence: f32,
}

/// A row-major dense motion field produced by an optical-flow estimator.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseMotionField {
    width: u32,
    height: u32,
    values: Vec<DenseMotionVector>,
}

/// Errors returned when reducing dense motion fields to a camera trajectory.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MotionSequenceError {
    /// The sequence must contain at least one field.
    Empty,
    /// Fields in one sequence must have identical extents.
    MismatchedExtent,
    /// The confidence threshold must be finite and lie in `[0, 1]`.
    InvalidConfidenceThreshold,
    /// A field contains no samples meeting the confidence threshold.
    NoReliableMotion {
        /// Zero-based index of the field with no reliable samples.
        index: usize,
    },
}

impl std::fmt::Display for MotionSequenceError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => formatter.write_str("motion sequence must contain at least one field"),
            Self::MismatchedExtent => {
                formatter.write_str("motion fields must have matching extents")
            }
            Self::InvalidConfidenceThreshold => {
                formatter.write_str("motion confidence threshold must be finite and in [0, 1]")
            }
            Self::NoReliableMotion { index } => {
                write!(formatter, "motion field {index} has no reliable samples")
            }
        }
    }
}

impl std::error::Error for MotionSequenceError {}

impl DenseMotionField {
    fn new(width: u32, height: u32, values: Vec<DenseMotionVector>) -> Self {
        Self {
            width,
            height,
            values,
        }
    }

    /// Returns the field extent.
    pub const fn extent(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Returns the semantic motion-field descriptor for this result.
    pub fn descriptor(&self) -> MotionFieldDesc {
        MotionFieldDesc::new(
            Extent::new_2d(self.width, self.height),
            MotionVectorConvention::ReferenceToCurrent,
            fluxen_core::MotionVectorUnits::PixelsPerFrame,
        )
        .expect("dense motion fields are created with non-zero extents")
    }

    /// Returns row-major motion samples.
    pub fn values(&self) -> &[DenseMotionVector] {
        &self.values
    }

    /// Returns the sample at `(x, y)`, if it lies inside the field.
    pub fn get(&self, x: u32, y: u32) -> Option<DenseMotionVector> {
        (x < self.width && y < self.height).then(|| self.values[(y * self.width + x) as usize])
    }
}

/// Reduces consecutive dense fields into an accumulated camera trajectory.
///
/// Each field describes reference-to-current motion. Samples below `min_confidence` are ignored,
/// and the remaining vectors are confidence-weighted before being accumulated into a trajectory
/// suitable for [`stabilization_corrections`].
pub fn trajectory_from_dense_motion(
    fields: &[DenseMotionField],
    min_confidence: f32,
) -> Result<Vec<TrajectoryPoint>, MotionSequenceError> {
    if fields.is_empty() {
        return Err(MotionSequenceError::Empty);
    }
    if !min_confidence.is_finite() || !(0.0..=1.0).contains(&min_confidence) {
        return Err(MotionSequenceError::InvalidConfidenceThreshold);
    }
    let extent = fields[0].extent();
    let mut trajectory = Vec::with_capacity(fields.len() + 1);
    let mut position = TrajectoryPoint::default();
    trajectory.push(position);
    for (index, field) in fields.iter().enumerate() {
        if field.extent() != extent {
            return Err(MotionSequenceError::MismatchedExtent);
        }
        let (dx, dy, weight) = field
            .values()
            .iter()
            .filter(|sample| sample.confidence >= min_confidence && sample.confidence.is_finite())
            .fold((0.0, 0.0, 0.0), |(dx, dy, weight), sample| {
                (
                    dx + sample.dx * sample.confidence,
                    dy + sample.dy * sample.confidence,
                    weight + sample.confidence,
                )
            });
        if weight <= f32::EPSILON {
            return Err(MotionSequenceError::NoReliableMotion { index });
        }
        position.x += dx / weight;
        position.y += dy / weight;
        trajectory.push(position);
    }
    Ok(trajectory)
}

/// A single-precision complex value used by the portable FFT reference path.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex32 {
    /// Real component.
    pub re: f32,
    /// Imaginary component.
    pub im: f32,
}

impl Complex32 {
    /// Creates a complex value from its real and imaginary components.
    pub const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }
}

/// Errors returned by the CPU FFT reference implementation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FftError {
    /// FFT dimensions must be non-zero.
    ZeroExtent,
    /// The radix-2 reference requires power-of-two dimensions.
    NonPowerOfTwo,
    /// The input length does not match the declared dimensions.
    InputLength {
        /// Required input length in values.
        expected: usize,
        /// Actual input length in values.
        actual: usize,
    },
}

impl std::fmt::Display for FftError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ZeroExtent => formatter.write_str("FFT dimensions must be non-zero"),
            Self::NonPowerOfTwo => formatter.write_str("FFT dimensions must be powers of two"),
            Self::InputLength { expected, actual } => {
                write!(
                    formatter,
                    "expected {expected} complex values, received {actual}"
                )
            }
        }
    }
}

impl std::error::Error for FftError {}

/// Builds a separable radix-2 FFT as backend-neutral compute passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fft2d {
    width: u32,
    height: u32,
    inverse: bool,
}

impl Fft2d {
    /// Creates a forward 2D FFT plan for a power-of-two extent.
    pub fn forward(width: u32, height: u32) -> Result<Self, FftError> {
        Self::new(width, height, false)
    }

    /// Creates an inverse 2D FFT plan for a power-of-two extent.
    pub fn inverse(width: u32, height: u32) -> Result<Self, FftError> {
        Self::new(width, height, true)
    }

    fn new(width: u32, height: u32, inverse: bool) -> Result<Self, FftError> {
        if width == 0 || height == 0 {
            return Err(FftError::ZeroExtent);
        }
        if !width.is_power_of_two() || !height.is_power_of_two() {
            return Err(FftError::NonPowerOfTwo);
        }
        Ok(Self {
            width,
            height,
            inverse,
        })
    }

    /// Returns the dimensions processed by this plan.
    pub const fn extent(self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Appends FFT stages to a graph and returns the final complex RGBA32Float texture.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, GraphError> {
        let input_desc = graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        if input_desc.dimension != ResourceDimension::D2
            || input_desc.format != PixelFormat::Rgba32Float
            || input_desc.extent.width != self.width
            || input_desc.extent.height != self.height
        {
            return Err(GraphError::UnsupportedTextureFormat { texture: input });
        }

        let mut current = input;
        let bit_reverse_shader = ShaderId::new("motionforge.fft.bit_reverse");
        let stage_shader = ShaderId::new("motionforge.fft.stage");
        graph.register_wgsl(bit_reverse_shader.clone(), FFT_BIT_REVERSE_WGSL)?;
        graph.register_wgsl(stage_shader.clone(), FFT_STAGE_WGSL)?;
        for (axis, length) in [(0_u32, self.width), (1_u32, self.height)] {
            let bit_reversed = graph.create_texture(TextureDesc::rgba32_float_2d(
                self.width,
                self.height,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ))?;
            graph.add_compute_pass(ComputePass {
                label: format!(
                    "{} FFT {} bit reversal",
                    if self.inverse { "inverse" } else { "forward" },
                    if axis == 0 { "row" } else { "column" }
                ),
                shader: bit_reverse_shader.clone(),
                reads: vec![current],
                writes: vec![bit_reversed],
                workgroups: [self.width.div_ceil(16), self.height.div_ceil(16), 1],
                parameters: fft_bit_reverse_parameters(self.width, self.height, axis),
            })?;
            current = bit_reversed;
            let mut stage_size = 2_u32;
            while stage_size <= length {
                let output = graph.create_texture(TextureDesc::rgba32_float_2d(
                    self.width,
                    self.height,
                    TextureUsage::SAMPLED | TextureUsage::STORAGE,
                ))?;
                let scale = if self.inverse && stage_size == length {
                    1.0 / length as f32
                } else {
                    1.0
                };
                graph.add_compute_pass(ComputePass {
                    label: format!(
                        "{} FFT {} stage {stage_size}",
                        if self.inverse { "inverse" } else { "forward" },
                        if axis == 0 { "row" } else { "column" }
                    ),
                    shader: stage_shader.clone(),
                    reads: vec![current],
                    writes: vec![output],
                    workgroups: [self.width.div_ceil(16), self.height.div_ceil(16), 1],
                    parameters: fft_stage_parameters(
                        self.width,
                        self.height,
                        stage_size,
                        axis,
                        self.inverse,
                        scale,
                    ),
                })?;
                current = output;
                stage_size <<= 1;
            }
        }
        Ok(current)
    }
}

fn fft_stage_parameters(
    width: u32,
    height: u32,
    stage_size: u32,
    axis: u32,
    inverse: bool,
    scale: f32,
) -> Vec<u8> {
    let mut bytes = vec![0_u8; 32];
    bytes[0..4].copy_from_slice(&width.to_ne_bytes());
    bytes[4..8].copy_from_slice(&height.to_ne_bytes());
    bytes[8..12].copy_from_slice(&stage_size.to_ne_bytes());
    bytes[12..16].copy_from_slice(&axis.to_ne_bytes());
    bytes[16..20].copy_from_slice(&(inverse as u32).to_ne_bytes());
    bytes[20..24].copy_from_slice(&scale.to_ne_bytes());
    bytes
}

fn fft_bit_reverse_parameters(width: u32, height: u32, axis: u32) -> Vec<u8> {
    let mut bytes = vec![0_u8; 16];
    bytes[0..4].copy_from_slice(&width.to_ne_bytes());
    bytes[4..8].copy_from_slice(&height.to_ne_bytes());
    bytes[8..12].copy_from_slice(&axis.to_ne_bytes());
    bytes
}

/// Builds a GPU phase-correlation graph for two RGBA8 frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhaseCorrelation {
    width: u32,
    height: u32,
}

impl PhaseCorrelation {
    /// Creates a phase-correlation plan for a power-of-two extent.
    pub fn new(width: u32, height: u32) -> Result<Self, FftError> {
        Fft2d::forward(width, height)?;
        Ok(Self { width, height })
    }

    /// Returns the frame extent required by this plan.
    pub const fn extent(self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Adds conversion, forward FFT, cross-power, and inverse FFT passes.
    ///
    /// The returned RGBA32Float texture contains the correlation surface. Its maximum is the
    /// integer displacement using the same convention as [`phase_correlate_rgba8`].
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        reference: TextureId,
        current: TextureId,
    ) -> Result<TextureId, GraphError> {
        for texture in [reference, current] {
            let desc = graph
                .texture_desc(texture)
                .ok_or(GraphError::UnknownTexture { texture })?;
            if desc.dimension != ResourceDimension::D2
                || desc.format != PixelFormat::Rgba8
                || desc.extent.width != self.width
                || desc.extent.height != self.height
            {
                return Err(GraphError::UnsupportedTextureFormat { texture });
            }
        }

        let luma_shader = ShaderId::new("motionforge.phase_correlation.luma");
        let cross_power_shader = ShaderId::new("motionforge.phase_correlation.cross_power");
        graph.register_wgsl(luma_shader.clone(), PHASE_CORRELATION_LUMA_WGSL)?;
        graph.register_wgsl(
            cross_power_shader.clone(),
            PHASE_CORRELATION_CROSS_POWER_WGSL,
        )?;
        let luma_parameters = phase_correlation_parameters(self.width, self.height);
        let reference_luma = add_luma_pass(
            graph,
            reference,
            &luma_shader,
            &luma_parameters,
            self.width,
            self.height,
            "reference",
        )?;
        let current_luma = add_luma_pass(
            graph,
            current,
            &luma_shader,
            &luma_parameters,
            self.width,
            self.height,
            "current",
        )?;
        let reference_spectrum = Fft2d::forward(self.width, self.height)
            .expect("phase-correlation dimensions were validated")
            .add_to_graph(graph, reference_luma)?;
        let current_spectrum = Fft2d::forward(self.width, self.height)
            .expect("phase-correlation dimensions were validated")
            .add_to_graph(graph, current_luma)?;
        let cross_power = graph.create_texture(TextureDesc::rgba32_float_2d(
            self.width,
            self.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        graph.add_compute_pass(ComputePass {
            label: "phase correlation cross-power spectrum".into(),
            shader: cross_power_shader,
            reads: vec![reference_spectrum, current_spectrum],
            writes: vec![cross_power],
            workgroups: [self.width.div_ceil(16), self.height.div_ceil(16), 1],
            parameters: luma_parameters,
        })?;
        Fft2d::inverse(self.width, self.height)
            .expect("phase-correlation dimensions were validated")
            .add_to_graph(graph, cross_power)
    }
}

fn add_luma_pass(
    graph: &mut RenderGraph,
    input: TextureId,
    shader: &ShaderId,
    parameters: &[u8],
    width: u32,
    height: u32,
    label: &str,
) -> Result<TextureId, GraphError> {
    let output = graph.create_texture(TextureDesc::rgba32_float_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::STORAGE,
    ))?;
    graph.add_compute_pass(ComputePass {
        label: format!("phase correlation {label} luminance"),
        shader: shader.clone(),
        reads: vec![input],
        writes: vec![output],
        workgroups: [width.div_ceil(16), height.div_ceil(16), 1],
        parameters: parameters.to_vec(),
    })?;
    Ok(output)
}

fn phase_correlation_parameters(width: u32, height: u32) -> Vec<u8> {
    let mut bytes = vec![0_u8; 16];
    bytes[0..4].copy_from_slice(&width.to_ne_bytes());
    bytes[4..8].copy_from_slice(&height.to_ne_bytes());
    bytes
}

/// Integer translation estimated from two frames.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TranslationEstimate {
    /// Horizontal displacement of the current frame relative to the reference frame.
    pub dx: i32,
    /// Vertical displacement of the current frame relative to the reference frame.
    pub dy: i32,
    /// Normalized correlation score in the range `[-1, 1]`.
    pub score: f32,
}

impl TranslationEstimate {
    /// Returns the estimated displacement as a semantic motion vector.
    pub const fn vector(self) -> MotionVector {
        MotionVector {
            dx: self.dx,
            dy: self.dy,
        }
    }

    /// Returns the normalized correlation score as motion confidence.
    pub const fn confidence(self) -> f32 {
        self.score
    }
}

/// A continuous camera trajectory sample in pixel coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TrajectoryPoint {
    /// Horizontal accumulated motion.
    pub x: f32,
    /// Vertical accumulated motion.
    pub y: f32,
}

/// Errors returned by trajectory smoothing helpers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrajectoryError {
    /// The smoothing radius must be positive.
    ZeroRadius,
    /// A trajectory sample contains a non-finite coordinate.
    NonFiniteSample,
    /// The stabilization zoom factor must be finite and positive.
    InvalidZoom,
}

/// Configuration for camera-trajectory stabilization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StabilizationConfig {
    /// Radius of the centered smoothing window in frames.
    pub smoothing_radius: usize,
}

impl StabilizationConfig {
    /// Creates a stabilization configuration.
    pub const fn new(smoothing_radius: usize) -> Result<Self, TrajectoryError> {
        if smoothing_radius == 0 {
            Err(TrajectoryError::ZeroRadius)
        } else {
            Ok(Self { smoothing_radius })
        }
    }
}

impl std::fmt::Display for TrajectoryError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ZeroRadius => formatter.write_str("trajectory smoothing radius must be positive"),
            Self::NonFiniteSample => formatter.write_str("trajectory samples must be finite"),
            Self::InvalidZoom => {
                formatter.write_str("stabilization zoom must be finite and positive")
            }
        }
    }
}

impl std::error::Error for TrajectoryError {}

/// Smooths a camera trajectory with a centered moving-average window.
pub fn smooth_trajectory(
    samples: &[TrajectoryPoint],
    radius: usize,
) -> Result<Vec<TrajectoryPoint>, TrajectoryError> {
    if radius == 0 {
        return Err(TrajectoryError::ZeroRadius);
    }
    if samples
        .iter()
        .any(|sample| !sample.x.is_finite() || !sample.y.is_finite())
    {
        return Err(TrajectoryError::NonFiniteSample);
    }
    let mut output = Vec::with_capacity(samples.len());
    for index in 0..samples.len() {
        let start = index.saturating_sub(radius);
        let end = (index + radius + 1).min(samples.len());
        let count = (end - start) as f32;
        let (x, y) = samples[start..end]
            .iter()
            .fold((0.0, 0.0), |(x, y), sample| (x + sample.x, y + sample.y));
        output.push(TrajectoryPoint {
            x: x / count,
            y: y / count,
        });
    }
    Ok(output)
}

/// Computes the camera compensation offset for every trajectory sample.
pub fn stabilization_corrections(
    samples: &[TrajectoryPoint],
    config: StabilizationConfig,
) -> Result<Vec<TrajectoryPoint>, TrajectoryError> {
    let smoothed = smooth_trajectory(samples, config.smoothing_radius)?;
    Ok(samples
        .iter()
        .zip(smoothed)
        .map(|(original, target)| TrajectoryPoint {
            x: target.x - original.x,
            y: target.y - original.y,
        })
        .collect())
}

/// Policy used when stabilization needs to hide transparent warp borders.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StabilizationCrop {
    /// Keep the original extent and expose transparent borders.
    Transparent,
    /// Scale around the frame center by a validated factor before applying the correction.
    Zoom(f32),
}

/// A validated output-to-input transform for one stabilized frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StabilizationTransform {
    /// Camera-motion compensation in pixels.
    pub correction: TrajectoryPoint,
    /// Border/crop policy applied around the frame center.
    pub crop: StabilizationCrop,
}

/// Per-row rolling-shutter displacement model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RollingShutterCorrection {
    /// Horizontal displacement across the full frame readout.
    pub dx: f32,
    /// Vertical displacement across the full frame readout.
    pub dy: f32,
    /// Fraction of the model applied to the current frame.
    pub strength: f32,
}

impl RollingShutterCorrection {
    /// Creates a finite rolling-shutter model with bounded strength.
    pub fn new(dx: f32, dy: f32, strength: f32) -> Result<Self, MotionError> {
        if !dx.is_finite()
            || !dy.is_finite()
            || !strength.is_finite()
            || !(0.0..=1.0).contains(&strength)
        {
            return Err(MotionError::InvalidTransform);
        }
        Ok(Self { dx, dy, strength })
    }

    /// Encodes dimensions and the row-time displacement model.
    pub fn parameters(self, extent: Extent) -> Vec<u8> {
        [
            extent.width as f32,
            extent.height as f32,
            self.dx,
            self.dy,
            self.strength,
            0.0,
            0.0,
            0.0,
        ]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect()
    }

    /// Appends a per-row warp pass to a backend-neutral graph.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, GraphError> {
        let descriptor = graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        if descriptor.dimension != ResourceDimension::D2 || descriptor.format != PixelFormat::Rgba8
        {
            return Err(GraphError::UnsupportedTextureFormat { texture: input });
        }
        let output = graph.create_texture(TextureDesc::rgba8_2d(
            descriptor.extent.width,
            descriptor.extent.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        graph.register_wgsl(
            ShaderId::new("motionforge.warp.rolling-shutter"),
            ROLLING_SHUTTER_WGSL,
        )?;
        graph.add_compute_pass(ComputePass {
            label: "rolling shutter correction".into(),
            shader: ShaderId::new("motionforge.warp.rolling-shutter"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [
                descriptor.extent.width.div_ceil(16),
                descriptor.extent.height.div_ceil(16),
                1,
            ],
            parameters: self.parameters(descriptor.extent),
        })?;
        Ok(output)
    }
}

/// Applies the rolling-shutter model with nearest-neighbor sampling on RGBA8 host data.
pub fn rolling_shutter_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: RollingShutterCorrection,
) -> Result<Vec<u8>, MotionError> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(MotionError::ImageTooLarge)?;
    if input.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: input.len(),
        });
    }
    let mut output = vec![0; expected];
    let center = (height.saturating_sub(1)) as f32 * 0.5;
    for y in 0..height {
        let row = if center == 0.0 {
            0.0
        } else {
            (y as f32 - center) / center
        };
        let offset_x = config.dx * row * config.strength;
        let offset_y = config.dy * row * config.strength;
        for x in 0..width {
            let source_x = (x as f32 - offset_x).round() as i32;
            let source_y = (y as f32 - offset_y).round() as i32;
            let destination = ((y * width + x) * 4) as usize;
            if source_x >= 0 && source_x < width as i32 && source_y >= 0 && source_y < height as i32
            {
                let source = ((source_y as u32 * width + source_x as u32) * 4) as usize;
                output[destination..destination + 4].copy_from_slice(&input[source..source + 4]);
            }
        }
    }
    Ok(output)
}

impl StabilizationTransform {
    /// Creates a transform and rejects non-finite corrections or invalid zoom factors.
    pub fn new(
        correction: TrajectoryPoint,
        crop: StabilizationCrop,
    ) -> Result<Self, TrajectoryError> {
        if !correction.x.is_finite() || !correction.y.is_finite() {
            return Err(TrajectoryError::NonFiniteSample);
        }
        if let StabilizationCrop::Zoom(zoom) = crop
            && (!zoom.is_finite() || zoom <= 0.0)
        {
            return Err(TrajectoryError::InvalidZoom);
        }
        Ok(Self { correction, crop })
    }

    /// Returns the affine output-to-input transform for the supplied frame extent.
    pub fn affine(self, extent: Extent) -> AffineWarp {
        let zoom = match self.crop {
            StabilizationCrop::Transparent => 1.0,
            StabilizationCrop::Zoom(value) => value,
        };
        let center_x = extent.width as f32 * 0.5;
        let center_y = extent.height as f32 * 0.5;
        let inverse = 1.0 / zoom;
        AffineWarp::new(
            [inverse, 0.0, center_x * (1.0 - inverse) - self.correction.x],
            [0.0, inverse, center_y * (1.0 - inverse) - self.correction.y],
        )
    }

    /// Appends the stabilized affine warp to a backend-neutral graph.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, GraphError> {
        let extent = graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?
            .extent;
        self.affine(extent).add_to_graph(graph, input)
    }
}

/// Errors returned by the CPU motion-estimation reference path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotionError {
    /// Image dimensions exceeded host allocation limits.
    ImageTooLarge,
    /// An input slice does not match the declared RGBA8 dimensions.
    InputLength {
        /// Required input length in bytes.
        expected: usize,
        /// Actual input length in bytes.
        actual: usize,
    },
    /// The search window cannot be represented by the declared image dimensions.
    InvalidSearchWindow,
    /// A projective transform contains non-finite coefficients or a singular denominator.
    InvalidTransform,
    /// Phase correlation requires non-zero power-of-two dimensions.
    InvalidFftExtent,
    /// A correlation surface does not contain one RGBA32Float texel per pixel.
    CorrelationSurfaceLength {
        /// Required input length in bytes.
        expected: usize,
        /// Actual input length in bytes.
        actual: usize,
    },
    /// The optical-flow window must have a positive radius and fit inside the image.
    InvalidFlowWindow,
}

impl std::fmt::Display for MotionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ImageTooLarge => formatter.write_str("image dimensions exceed host limits"),
            Self::InputLength { expected, actual } => {
                write!(
                    formatter,
                    "expected {expected} RGBA8 bytes, received {actual}"
                )
            }
            Self::InvalidSearchWindow => {
                formatter.write_str("motion search window must fit within the image")
            }
            Self::InvalidTransform => formatter.write_str("projective transform is invalid"),
            Self::InvalidFftExtent => {
                formatter.write_str("phase correlation requires power-of-two dimensions")
            }
            Self::CorrelationSurfaceLength { expected, actual } => write!(
                formatter,
                "expected {expected} RGBA32Float correlation bytes, received {actual}"
            ),
            Self::InvalidFlowWindow => {
                formatter.write_str("optical-flow window must fit inside the image")
            }
        }
    }
}

impl std::error::Error for MotionError {}

/// Configuration for a motion-independent temporal accumulation pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemporalBlend {
    /// Contribution of the previous frame in the output, in the inclusive range `[0, 1]`.
    pub history_weight: f32,
}

impl TemporalBlend {
    /// Creates a temporal blend configuration.
    pub fn new(history_weight: f32) -> Result<Self, TemporalError> {
        if !history_weight.is_finite() || !(0.0..=1.0).contains(&history_weight) {
            return Err(TemporalError::InvalidHistoryWeight);
        }
        Ok(Self { history_weight })
    }

    /// Serializes current/history weights for the temporal blend shader.
    pub fn parameters(self) -> Vec<u8> {
        [1.0 - self.history_weight, self.history_weight, 0.0, 0.0]
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect()
    }
}

/// Motion-independent temporal denoise policy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemporalDenoise {
    /// History contribution for pixels below the difference threshold.
    pub history_weight: f32,
    /// Per-channel normalized difference above which history is rejected.
    pub difference_threshold: f32,
}

impl TemporalDenoise {
    /// Creates a denoise policy with bounded history weight and threshold.
    pub fn new(history_weight: f32, difference_threshold: f32) -> Result<Self, TemporalError> {
        if !history_weight.is_finite()
            || !(0.0..=1.0).contains(&history_weight)
            || !difference_threshold.is_finite()
            || !(0.0..=1.0).contains(&difference_threshold)
        {
            return Err(TemporalError::InvalidDenoiseParameters);
        }
        Ok(Self {
            history_weight,
            difference_threshold,
        })
    }

    /// Serializes current/history weights and the threshold for the GPU pass.
    pub fn parameters(self) -> Vec<u8> {
        [
            1.0 - self.history_weight,
            self.history_weight,
            self.difference_threshold,
            0.0,
        ]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect()
    }
}

/// Linear two-frame interpolation policy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameInterpolation {
    /// Position between the first and second frame, in `[0, 1]`.
    pub position: f32,
}

impl FrameInterpolation {
    /// Creates a validated linear interpolation policy.
    pub fn new(position: f32) -> Result<Self, TemporalError> {
        if !position.is_finite() || !(0.0..=1.0).contains(&position) {
            return Err(TemporalError::InvalidInterpolationPosition);
        }
        Ok(Self { position })
    }

    /// Serializes the interpolation position for a GPU pass.
    pub fn parameters(self) -> Vec<u8> {
        [self.position, 0.0, 0.0, 0.0]
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect()
    }
}

/// Errors returned by temporal reference implementations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemporalError {
    /// The history contribution is not finite or is outside `[0, 1]`.
    InvalidHistoryWeight,
    /// Image dimensions exceed host allocation limits.
    ImageTooLarge,
    /// The current and history buffers do not match the declared RGBA8 dimensions.
    InputLength {
        /// Required input length in bytes.
        expected: usize,
        /// Actual input length in bytes.
        actual: usize,
    },
    /// The current and history buffers have different lengths.
    MismatchedInputs,
    /// Denoise history weight or threshold is invalid.
    InvalidDenoiseParameters,
    /// Interpolation position is not in `[0, 1]`.
    InvalidInterpolationPosition,
}

impl std::fmt::Display for TemporalError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidHistoryWeight => {
                formatter.write_str("history weight must be finite and in [0, 1]")
            }
            Self::ImageTooLarge => formatter.write_str("image dimensions exceed host limits"),
            Self::InputLength { expected, actual } => {
                write!(
                    formatter,
                    "expected {expected} RGBA8 bytes, received {actual}"
                )
            }
            Self::MismatchedInputs => {
                formatter.write_str("current and history images differ in size")
            }
            Self::InvalidDenoiseParameters => {
                formatter.write_str("temporal denoise parameters are invalid")
            }
            Self::InvalidInterpolationPosition => {
                formatter.write_str("interpolation position must be finite and in [0, 1]")
            }
        }
    }
}

impl std::error::Error for TemporalError {}

/// Applies temporal accumulation to two tightly packed RGBA8 images on the host.
pub fn temporal_blend_rgba8(
    current: &[u8],
    history: &[u8],
    width: u32,
    height: u32,
    config: TemporalBlend,
) -> Result<Vec<u8>, TemporalError> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(TemporalError::ImageTooLarge)?;
    if current.len() != expected {
        return Err(TemporalError::InputLength {
            expected,
            actual: current.len(),
        });
    }
    if history.len() != expected {
        return Err(TemporalError::InputLength {
            expected,
            actual: history.len(),
        });
    }
    if !config.history_weight.is_finite() || !(0.0..=1.0).contains(&config.history_weight) {
        return Err(TemporalError::InvalidHistoryWeight);
    }
    let current_weight = 1.0 - config.history_weight;
    Ok(current
        .iter()
        .zip(history)
        .map(|(current, history)| {
            ((*current as f32 * current_weight + *history as f32 * config.history_weight).round())
                as u8
        })
        .collect())
}

/// Applies thresholded temporal denoising to two tightly packed RGBA8 images.
pub fn temporal_denoise_rgba8(
    current: &[u8],
    history: &[u8],
    width: u32,
    height: u32,
    config: TemporalDenoise,
) -> Result<Vec<u8>, TemporalError> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(TemporalError::ImageTooLarge)?;
    if current.len() != expected {
        return Err(TemporalError::InputLength {
            expected,
            actual: current.len(),
        });
    }
    if history.len() != expected {
        return Err(TemporalError::InputLength {
            expected,
            actual: history.len(),
        });
    }
    let (current_chunks, _) = current.as_chunks::<4>();
    let (history_chunks, _) = history.as_chunks::<4>();
    Ok(current_chunks
        .iter()
        .zip(history_chunks)
        .flat_map(|(current, history)| {
            let stable = (0..3).all(|channel| {
                (current[channel] as f32 - history[channel] as f32).abs() / 255.0
                    <= config.difference_threshold
            });
            (0..4).map(move |channel| {
                if stable {
                    (current[channel] as f32 * (1.0 - config.history_weight)
                        + history[channel] as f32 * config.history_weight)
                        .round() as u8
                } else {
                    current[channel]
                }
            })
        })
        .collect())
}

/// Linearly interpolates two packed RGBA8 images at a requested temporal position.
pub fn interpolate_rgba8(
    first: &[u8],
    second: &[u8],
    width: u32,
    height: u32,
    config: FrameInterpolation,
) -> Result<Vec<u8>, TemporalError> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(TemporalError::ImageTooLarge)?;
    if first.len() != expected {
        return Err(TemporalError::InputLength {
            expected,
            actual: first.len(),
        });
    }
    if second.len() != expected {
        return Err(TemporalError::InputLength {
            expected,
            actual: second.len(),
        });
    }
    Ok(first
        .iter()
        .zip(second)
        .map(|(first, second)| {
            (*first as f32 * (1.0 - config.position) + *second as f32 * config.position).round()
                as u8
        })
        .collect())
}

/// Encodes a Sobel gradient magnitude pass for an RGBA8 image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sobel;

impl Sobel {
    /// Encodes the Sobel pass and returns an RGBA8 output texture.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, GraphError> {
        let input_desc = graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        if input_desc.dimension != ResourceDimension::D2 || input_desc.format != PixelFormat::Rgba8
        {
            return Err(GraphError::UnsupportedTextureFormat { texture: input });
        }
        let output = graph.create_texture(fluxen_core::TextureDesc::rgba8_2d(
            input_desc.extent.width,
            input_desc.extent.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        graph.add_compute_pass(ComputePass {
            label: "sobel gradient".into(),
            shader: ShaderId::new("motionforge.sobel.gradient"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [
                input_desc.extent.width.div_ceil(16),
                input_desc.extent.height.div_ceil(16),
                1,
            ],
            parameters: self.parameters(input_desc.extent),
        })?;
        Ok(output)
    }

    /// Serializes the dimensions consumed by the Sobel shader.
    pub fn parameters(self, extent: Extent) -> Vec<u8> {
        let mut bytes = vec![0_u8; 16];
        bytes[0..4].copy_from_slice(&extent.width.to_ne_bytes());
        bytes[4..8].copy_from_slice(&extent.height.to_ne_bytes());
        bytes
    }
}

/// Applies a Sobel gradient magnitude to a packed RGBA8 image on the host.
pub fn sobel_rgba8(input: &[u8], width: u32, height: u32) -> Result<Vec<u8>, SobelError> {
    let extent = Extent::new_2d(width, height);
    let expected = extent
        .element_count()
        .and_then(|pixels| pixels.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
        .ok_or(SobelError::ImageTooLarge)?;
    if input.len() != expected {
        return Err(SobelError::InputLength {
            expected,
            actual: input.len(),
        });
    }
    if width == 0 || height == 0 {
        return Ok(Vec::new());
    }

    let luma = |x: i32, y: i32| {
        let x = x.clamp(0, width as i32 - 1) as usize;
        let y = y.clamp(0, height as i32 - 1) as usize;
        let index = (y * width as usize + x) * 4;
        0.299 * input[index] as f32
            + 0.587 * input[index + 1] as f32
            + 0.114 * input[index + 2] as f32
    };
    let mut output = vec![0_u8; input.len()];
    for y in 0..height as i32 {
        for x in 0..width as i32 {
            let gx = luma(x + 1, y - 1) + 2.0 * luma(x + 1, y) + luma(x + 1, y + 1)
                - luma(x - 1, y - 1)
                - 2.0 * luma(x - 1, y)
                - luma(x - 1, y + 1);
            let gy = luma(x - 1, y + 1) + 2.0 * luma(x, y + 1) + luma(x + 1, y + 1)
                - luma(x - 1, y - 1)
                - 2.0 * luma(x, y - 1)
                - luma(x + 1, y - 1);
            let magnitude = (gx.mul_add(gx, gy * gy)).sqrt().clamp(0.0, 255.0) as u8;
            let index = (y as usize * width as usize + x as usize) * 4;
            output[index..index + 3].fill(magnitude);
            output[index + 3] = input[index + 3];
        }
    }
    Ok(output)
}

/// Errors returned by the reference Sobel implementation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SobelError {
    /// The image dimensions exceed host allocation limits.
    ImageTooLarge,
    /// The input slice does not match the declared RGBA8 image dimensions.
    InputLength {
        /// Required input length in bytes.
        expected: usize,
        /// Actual input length in bytes.
        actual: usize,
    },
}

impl std::fmt::Display for SobelError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ImageTooLarge => {
                formatter.write_str("image dimensions exceed host allocation limits")
            }
            Self::InputLength { expected, actual } => {
                write!(
                    formatter,
                    "expected {expected} RGBA8 bytes, received {actual}"
                )
            }
        }
    }
}

impl std::error::Error for SobelError {}

/// Errors returned by the reference blur implementation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BlurError {
    /// A zero-radius kernel is not useful as a blur.
    ZeroRadius,
    /// The initial fixed-size shader parameter array supports radii up to 31.
    RadiusTooLarge {
        /// Maximum supported radius in pixels.
        maximum: u32,
        /// Requested radius in pixels.
        actual: u32,
    },
    /// Sigma must be finite and positive.
    InvalidSigma,
    /// The image dimensions overflowed a host allocation size.
    ImageTooLarge,
    /// The input slice does not match the declared RGBA8 image dimensions.
    InputLength {
        /// Required input length in bytes.
        expected: usize,
        /// Actual input length in bytes.
        actual: usize,
    },
    /// The requested tile grid cannot process the image.
    InvalidTileGrid(TileGridError),
    /// The tile halo is smaller than the blur kernel radius.
    InsufficientHalo {
        /// Minimum halo required in pixels.
        required: u32,
        /// Halo supplied in pixels.
        actual: u32,
    },
}

impl std::fmt::Display for BlurError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ZeroRadius => formatter.write_str("blur radius must be positive"),
            Self::RadiusTooLarge { maximum, actual } => {
                write!(
                    formatter,
                    "blur radius {actual} exceeds the maximum supported radius {maximum}"
                )
            }
            Self::InvalidSigma => formatter.write_str("blur sigma must be finite and positive"),
            Self::ImageTooLarge => {
                formatter.write_str("image dimensions exceed host allocation limits")
            }
            Self::InputLength { expected, actual } => {
                write!(
                    formatter,
                    "expected {expected} RGBA8 bytes, received {actual}"
                )
            }
            Self::InvalidTileGrid(error) => write!(formatter, "invalid blur tile grid: {error}"),
            Self::InsufficientHalo { required, actual } => write!(
                formatter,
                "blur radius {required} requires tile halo {required}, got {actual}"
            ),
        }
    }
}

impl std::error::Error for BlurError {}

#[cfg(test)]
#[path = "algorithms_tests.rs"]
mod tests;
