//! Reusable image algorithms and shader assets for MotionForge.
//!
//! Algorithms in this crate describe work in terms of neutral MotionForge resources. They do
//! not own a wgpu device and can provide a deterministic host reference for validation.

use motionforge_core::{
    AlphaMode, BorderPolicy, ColorMetadata, ColorSpace, Extent, ImageDesc, MotionFieldDesc,
    MotionVectorConvention, PixelFormat, ResourceDimension, TextureDesc, TextureUsage, TileGrid,
    TileGridError, TileShape,
};
use motionforge_gpu::{ComputePass, GraphError, RenderGraph, ShaderId, TextureId};

mod blend;
#[path = "src/color_management.rs"]
mod color_management;
mod flare;
mod flare_tracking;

pub use blend::*;
pub use color_management::*;
pub use flare::*;
pub use flare_tracking::*;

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
    NoReliableMotion { index: usize },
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
            motionforge_core::MotionVectorUnits::PixelsPerFrame,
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
    InputLength { expected: usize, actual: usize },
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
    InputLength { expected: usize, actual: usize },
    /// The search window cannot be represented by the declared image dimensions.
    InvalidSearchWindow,
    /// A projective transform contains non-finite coefficients or a singular denominator.
    InvalidTransform,
    /// Phase correlation requires non-zero power-of-two dimensions.
    InvalidFftExtent,
    /// A correlation surface does not contain one RGBA32Float texel per pixel.
    CorrelationSurfaceLength { expected: usize, actual: usize },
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
    InputLength { expected: usize, actual: usize },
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

/// Configuration for a separable Gaussian blur.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianBlur {
    /// Radius of the kernel in pixels on either side of the center.
    pub radius: u32,
    /// Standard deviation of the Gaussian kernel.
    pub sigma: f32,
}

impl GaussianBlur {
    /// Creates a blur configuration after validating its numerical parameters.
    pub fn new(radius: u32, sigma: f32) -> Result<Self, BlurError> {
        if radius == 0 {
            return Err(BlurError::ZeroRadius);
        }
        if radius > 31 {
            return Err(BlurError::RadiusTooLarge {
                maximum: 31,
                actual: radius,
            });
        }
        if !sigma.is_finite() || sigma <= 0.0 {
            return Err(BlurError::InvalidSigma);
        }
        Ok(Self { radius, sigma })
    }

    /// Returns normalized kernel weights from left to right.
    pub fn weights(self) -> Vec<f32> {
        let radius = self.radius as i32;
        let scale = 1.0 / (2.0 * self.sigma * self.sigma);
        let mut weights = (-radius..=radius)
            .map(|offset| (-(offset * offset) as f32 * scale).exp())
            .collect::<Vec<_>>();
        let sum = weights.iter().sum::<f32>();
        for weight in &mut weights {
            *weight /= sum;
        }
        weights
    }

    /// Returns the number of workgroups needed for a 2D image.
    pub fn workgroups(self, extent: Extent, workgroup_size: [u32; 2]) -> [u32; 3] {
        [
            extent.width.div_ceil(workgroup_size[0]),
            extent.height.div_ceil(workgroup_size[1]),
            1,
        ]
    }

    /// Encodes the two-pass blur into a neutral render graph.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, GraphError> {
        let input_desc = graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        if input_desc.dimension != ResourceDimension::D2
            || !matches!(
                input_desc.format,
                PixelFormat::Rgba8 | PixelFormat::Rgba16Float | PixelFormat::Rgba32Float
            )
        {
            return Err(GraphError::UnsupportedTextureFormat { texture: input });
        }

        let intermediate = graph.create_texture(motionforge_core::TextureDesc {
            format: input_desc.format,
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ..input_desc
        })?;
        let output = graph.create_texture(motionforge_core::TextureDesc {
            format: input_desc.format,
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ..input_desc
        })?;
        let parameters = self.parameters(input_desc.extent);
        let workgroups = self.workgroups(input_desc.extent, [16, 16]);

        graph.add_compute_pass(ComputePass {
            label: "gaussian blur horizontal".into(),
            shader: ShaderId::new("motionforge.gaussian.horizontal"),
            reads: vec![input],
            writes: vec![intermediate],
            workgroups,
            parameters: parameters.clone(),
        })?;
        graph.add_compute_pass(ComputePass {
            label: "gaussian blur vertical".into(),
            shader: ShaderId::new("motionforge.gaussian.vertical"),
            reads: vec![intermediate],
            writes: vec![output],
            workgroups,
            parameters,
        })?;

        Ok(output)
    }

    /// Serializes the stable uniform payload expected by the blur shaders.
    pub fn parameters(self, extent: Extent) -> Vec<u8> {
        let mut bytes = vec![0_u8; 4 * 4 + 64 * 4];
        bytes[0..4].copy_from_slice(&extent.width.to_ne_bytes());
        bytes[4..8].copy_from_slice(&extent.height.to_ne_bytes());
        bytes[8..12].copy_from_slice(&self.radius.to_ne_bytes());
        for (index, weight) in self.weights().into_iter().enumerate() {
            let start = 16 + index * 4;
            bytes[start..start + 4].copy_from_slice(&weight.to_ne_bytes());
        }
        bytes
    }
}

/// Validated parameters for a normalized RGB levels adjustment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Levels {
    /// Input value mapped to the beginning of the output range.
    pub input_black: f32,
    /// Input value mapped to the end of the output range.
    pub input_white: f32,
    /// Midtone curve exponent.
    pub gamma: f32,
    /// Output value used for the input black point.
    pub output_black: f32,
    /// Output value used for the input white point.
    pub output_white: f32,
}

impl Default for Levels {
    fn default() -> Self {
        Self {
            input_black: 0.0,
            input_white: 1.0,
            gamma: 1.0,
            output_black: 0.0,
            output_white: 1.0,
        }
    }
}

impl Levels {
    /// Creates levels parameters after validating normalized ranges.
    pub fn new(
        input_black: f32,
        input_white: f32,
        gamma: f32,
        output_black: f32,
        output_white: f32,
    ) -> Result<Self, ColorEffectError> {
        let values = [input_black, input_white, gamma, output_black, output_white];
        if values.iter().any(|value| !value.is_finite())
            || !(0.0..=1.0).contains(&input_black)
            || !(0.0..=1.0).contains(&input_white)
            || !(0.0..=1.0).contains(&output_black)
            || !(0.0..=1.0).contains(&output_white)
            || input_white <= input_black
            || output_white < output_black
            || gamma <= 0.0
        {
            return Err(ColorEffectError::InvalidLevels);
        }
        Ok(Self {
            input_black,
            input_white,
            gamma,
            output_black,
            output_white,
        })
    }

    /// Serializes the stable 32-byte uniform payload used by the levels shader.
    pub fn parameters(self) -> Vec<u8> {
        color_parameters([
            self.input_black,
            self.input_white,
            self.gamma,
            0.0,
            self.output_black,
            self.output_white,
            0.0,
            0.0,
            0.0,
        ])
    }
}

/// Five-point per-channel tone curves with fixed, evenly spaced input anchors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Curves {
    /// Output values for the red channel at input values 0, .25, .5, .75, and 1.
    pub red: [f32; 5],
    /// Output values for the green channel at the same input anchors.
    pub green: [f32; 5],
    /// Output values for the blue channel at the same input anchors.
    pub blue: [f32; 5],
}

impl Default for Curves {
    fn default() -> Self {
        Self::identity()
    }
}

impl Curves {
    /// Creates monotonic normalized RGB curves.
    pub fn new(red: [f32; 5], green: [f32; 5], blue: [f32; 5]) -> Result<Self, ColorEffectError> {
        if [red, green, blue]
            .iter()
            .flatten()
            .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
            || [red, green, blue]
                .iter()
                .any(|channel| channel.windows(2).any(|pair| pair[1] < pair[0]))
        {
            return Err(ColorEffectError::InvalidCurves);
        }
        Ok(Self { red, green, blue })
    }

    /// Returns identity curves.
    pub const fn identity() -> Self {
        Self {
            red: [0.0, 0.25, 0.5, 0.75, 1.0],
            green: [0.0, 0.25, 0.5, 0.75, 1.0],
            blue: [0.0, 0.25, 0.5, 0.75, 1.0],
        }
    }

    /// Serializes the three channels as four aligned `vec4` values.
    pub fn parameters(self) -> Vec<u8> {
        [
            [self.red[0], self.red[1], self.red[2], self.red[3]],
            [self.red[4], self.green[0], self.green[1], self.green[2]],
            [self.green[3], self.green[4], self.blue[0], self.blue[1]],
            [self.blue[2], self.blue[3], self.blue[4], 0.0],
        ]
        .into_iter()
        .flatten()
        .flat_map(f32::to_ne_bytes)
        .collect()
    }

    /// Applies the curves to a tightly packed RGBA8 image.
    pub fn apply_rgba8(
        self,
        input: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, ColorEffectError> {
        map_rgba8(input, width, height, |pixel| {
            [
                (interpolate_curve(self.red, pixel[0]).clamp(0.0, 1.0) * 255.0).round() as u8,
                (interpolate_curve(self.green, pixel[1]).clamp(0.0, 1.0) * 255.0).round() as u8,
                (interpolate_curve(self.blue, pixel[2]).clamp(0.0, 1.0) * 255.0).round() as u8,
                (pixel[3].clamp(0.0, 1.0) * 255.0).round() as u8,
            ]
        })
    }

    /// Applies the curves to tightly packed native-endian RGBA32Float samples.
    pub fn apply_rgba32_float_bytes(
        self,
        input: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, ColorEffectError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(16))
            .ok_or(ColorEffectError::ImageTooLarge)?;
        if input.len() != expected {
            return Err(ColorEffectError::InputLength {
                expected,
                actual: input.len(),
            });
        }
        let mut output = Vec::with_capacity(input.len());
        let (pixels, _) = input.as_chunks::<16>();
        for pixel in pixels {
            for channel in 0..4 {
                let value = f32::from_ne_bytes(
                    pixel[channel * 4..channel * 4 + 4]
                        .try_into()
                        .expect("validated RGBA32Float sample width"),
                );
                let mapped = match channel {
                    0 => interpolate_curve_extended(self.red, value),
                    1 => interpolate_curve_extended(self.green, value),
                    2 => interpolate_curve_extended(self.blue, value),
                    _ => value,
                };
                output.extend_from_slice(&mapped.to_ne_bytes());
            }
        }
        Ok(output)
    }
}

/// Validated three-by-three unsharp-mask sharpening amount.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sharpen {
    /// Edge contribution, where zero is identity.
    pub amount: f32,
}

impl Sharpen {
    /// Creates a sharpening configuration in the practical `[0, 4]` range.
    pub fn new(amount: f32) -> Result<Self, ColorEffectError> {
        if !amount.is_finite() || !(0.0..=4.0).contains(&amount) {
            return Err(ColorEffectError::InvalidSharpen);
        }
        Ok(Self { amount })
    }

    /// Serializes the uniform payload used by the sharpening shader.
    pub fn parameters(self) -> Vec<u8> {
        color_parameters([self.amount, 0.0, 0.0, 0.0])
    }

    /// Applies a luminance-preserving 3x3 unsharp mask to RGBA8 pixels.
    pub fn apply_rgba8(
        self,
        input: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, ColorEffectError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(ColorEffectError::ImageTooLarge)?;
        if input.len() != expected {
            return Err(ColorEffectError::InputLength {
                expected,
                actual: input.len(),
            });
        }
        let mut output = input.to_vec();
        for y in 0..height {
            for x in 0..width {
                let index = ((y * width + x) * 4) as usize;
                for channel in 0..3 {
                    let center = input[index + channel] as f32;
                    let mut sum = 0.0;
                    let mut count: f32 = 0.0;
                    for oy in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                        for ox in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                            if ox == x && oy == y {
                                continue;
                            }
                            sum += input[((oy * width + ox) * 4) as usize + channel] as f32;
                            count += 1.0;
                        }
                    }
                    let detail = center - sum / count.max(1.0);
                    output[index + channel] =
                        (center + detail * self.amount).clamp(0.0, 255.0).round() as u8;
                }
            }
        }
        Ok(output)
    }
}

fn interpolate_curve(points: [f32; 5], value: f32) -> f32 {
    let position = value.clamp(0.0, 1.0) * 4.0;
    let index = (position.floor() as usize).min(3);
    points[index] + (points[index + 1] - points[index]) * (position - index as f32)
}

fn interpolate_curve_extended(points: [f32; 5], value: f32) -> f32 {
    if value > 1.0 {
        return points[4] + (value - 1.0) * (points[4] - points[3]) * 4.0;
    }
    if value < 0.0 {
        return points[0] + value * (points[1] - points[0]) * 4.0;
    }
    interpolate_curve(points, value)
}

/// Validated exposure adjustment measured in photographic stops.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Exposure {
    /// Exposure offset in stops.
    pub stops: f32,
}

/// Validated temporal brightness compensation for deflickering a frame sequence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Deflicker {
    /// Desired normalized mean luminance.
    pub target_luminance: f32,
    /// Blend between the measured correction and the identity correction.
    pub strength: f32,
}

impl Deflicker {
    /// Creates a deflicker policy with normalized target and correction strength.
    pub fn new(target_luminance: f32, strength: f32) -> Result<Self, ColorEffectError> {
        if !target_luminance.is_finite()
            || !(0.0..=1.0).contains(&target_luminance)
            || !strength.is_finite()
            || !(0.0..=1.0).contains(&strength)
        {
            return Err(ColorEffectError::InvalidDeflicker);
        }
        Ok(Self {
            target_luminance,
            strength,
        })
    }

    /// Returns the exposure correction for one measured frame luminance.
    pub fn exposure(self, measured_luminance: f32) -> Result<Exposure, ColorEffectError> {
        if !measured_luminance.is_finite() || measured_luminance <= 0.0 {
            return Err(ColorEffectError::InvalidDeflicker);
        }
        let ratio = self.target_luminance / measured_luminance;
        Exposure::new(ratio.log2() * self.strength)
    }
}

impl Exposure {
    /// Creates an exposure adjustment.
    pub fn new(stops: f32) -> Result<Self, ColorEffectError> {
        if !stops.is_finite() || !(-32.0..=32.0).contains(&stops) {
            return Err(ColorEffectError::InvalidExposure);
        }
        Ok(Self { stops })
    }

    /// Serializes the stable 16-byte uniform payload used by the exposure shader.
    pub fn parameters(self) -> Vec<u8> {
        color_parameters([self.stops, 0.0, 0.0, 0.0])
    }
}

/// Validated brightness and contrast adjustment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrightnessContrast {
    /// Additive brightness adjustment in normalized units.
    pub brightness: f32,
    /// Multiplicative contrast adjustment, where `1.0` is unchanged.
    pub contrast: f32,
}

impl BrightnessContrast {
    /// Creates brightness and contrast parameters.
    pub fn new(brightness: f32, contrast: f32) -> Result<Self, ColorEffectError> {
        if !brightness.is_finite()
            || !contrast.is_finite()
            || !(-1.0..=1.0).contains(&brightness)
            || !(0.0..=8.0).contains(&contrast)
        {
            return Err(ColorEffectError::InvalidBrightnessContrast);
        }
        Ok(Self {
            brightness,
            contrast,
        })
    }

    /// Serializes the stable 16-byte uniform payload used by the brightness/contrast shader.
    pub fn parameters(self) -> Vec<u8> {
        color_parameters([self.brightness, self.contrast, 0.0, 0.0])
    }
}

/// Validated standalone midtone gamma adjustment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gamma {
    /// Gamma exponent. Values below `1.0` lift midtones; values above `1.0` darken them.
    pub gamma: f32,
}

impl Default for Gamma {
    fn default() -> Self {
        Self { gamma: 1.0 }
    }
}

impl Gamma {
    /// Creates a gamma adjustment in the supported correction range.
    pub fn new(gamma: f32) -> Result<Self, ColorEffectError> {
        if !gamma.is_finite() || !(0.01..=8.0).contains(&gamma) {
            return Err(ColorEffectError::InvalidGamma);
        }
        Ok(Self { gamma })
    }

    /// Serializes the uniform payload used by the gamma shader.
    pub fn parameters(self) -> Vec<u8> {
        color_parameters([self.gamma, 0.0, 0.0, 0.0])
    }
}

/// White-balance correction expressed as a color temperature and tint offset.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WhiteBalance {
    /// Neutral white-point temperature in Kelvin.
    pub temperature_kelvin: f32,
    /// Green/magenta tint offset in normalized units.
    pub tint: f32,
}

impl Default for WhiteBalance {
    fn default() -> Self {
        Self {
            temperature_kelvin: 6500.0,
            tint: 0.0,
        }
    }
}

impl WhiteBalance {
    /// Creates a white-balance correction for a daylight-relative temperature.
    pub fn new(temperature_kelvin: f32, tint: f32) -> Result<Self, ColorEffectError> {
        if !temperature_kelvin.is_finite()
            || !(2000.0..=12000.0).contains(&temperature_kelvin)
            || !tint.is_finite()
            || !(-1.0..=1.0).contains(&tint)
        {
            return Err(ColorEffectError::InvalidWhiteBalance);
        }
        Ok(Self {
            temperature_kelvin,
            tint,
        })
    }

    /// Serializes the normalized temperature and tint shader payload.
    pub fn parameters(self) -> Vec<u8> {
        color_parameters([self.temperature_factor(), self.tint, 0.0, 0.0])
    }

    fn temperature_factor(self) -> f32 {
        ((self.temperature_kelvin - 6500.0) / 4500.0).clamp(-1.0, 1.0)
    }
}

/// Three-way lift, gamma, and gain color-wheel correction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiftGammaGain {
    /// Shadow offset per channel.
    pub lift: [f32; 3],
    /// Midtone exponent per channel.
    pub gamma: [f32; 3],
    /// Highlight multiplier per channel.
    pub gain: [f32; 3],
}

impl Default for LiftGammaGain {
    fn default() -> Self {
        Self {
            lift: [0.0; 3],
            gamma: [1.0; 3],
            gain: [1.0; 3],
        }
    }
}

impl LiftGammaGain {
    /// Creates a three-way correction with independently editable RGB channels.
    pub fn new(lift: [f32; 3], gamma: [f32; 3], gain: [f32; 3]) -> Result<Self, ColorEffectError> {
        if lift
            .iter()
            .any(|value| !value.is_finite() || !(-1.0..=1.0).contains(value))
            || gamma
                .iter()
                .any(|value| !value.is_finite() || !(0.01..=8.0).contains(value))
            || gain
                .iter()
                .any(|value| !value.is_finite() || !(0.0..=8.0).contains(value))
        {
            return Err(ColorEffectError::InvalidLiftGammaGain);
        }
        Ok(Self { lift, gamma, gain })
    }

    /// Serializes the three aligned `vec4` uniform values used by the shader.
    pub fn parameters(self) -> Vec<u8> {
        color_parameters([
            self.lift[0],
            self.lift[1],
            self.lift[2],
            0.0,
            self.gamma[0],
            self.gamma[1],
            self.gamma[2],
            0.0,
            self.gain[0],
            self.gain[1],
            self.gain[2],
            0.0,
        ])
    }
}

/// Luma-preserving saturation adjustment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Saturation {
    /// Saturation multiplier, where `1.0` is unchanged and `0.0` is monochrome.
    pub amount: f32,
}

impl Default for Saturation {
    fn default() -> Self {
        Self { amount: 1.0 }
    }
}

impl Saturation {
    /// Creates a saturation multiplier.
    pub fn new(amount: f32) -> Result<Self, ColorEffectError> {
        if !amount.is_finite() || !(0.0..=4.0).contains(&amount) {
            return Err(ColorEffectError::InvalidSaturation);
        }
        Ok(Self { amount })
    }

    /// Serializes the uniform payload used by the saturation shader.
    pub fn parameters(self) -> Vec<u8> {
        color_parameters([self.amount, 0.0, 0.0, 0.0])
    }
}

/// Adaptive saturation adjustment that protects already saturated colors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vibrance {
    /// Adaptive adjustment from `-1.0` to `1.0`.
    pub amount: f32,
}

impl Default for Vibrance {
    fn default() -> Self {
        Self { amount: 0.0 }
    }
}

impl Vibrance {
    /// Creates a vibrance adjustment.
    pub fn new(amount: f32) -> Result<Self, ColorEffectError> {
        if !amount.is_finite() || !(-1.0..=1.0).contains(&amount) {
            return Err(ColorEffectError::InvalidVibrance);
        }
        Ok(Self { amount })
    }

    /// Serializes the uniform payload used by the vibrance shader.
    pub fn parameters(self) -> Vec<u8> {
        color_parameters([self.amount, 0.0, 0.0, 0.0])
    }
}

/// Hue rotation in degrees around the neutral axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HueRotate {
    /// Rotation angle in degrees.
    pub degrees: f32,
}

impl Default for HueRotate {
    fn default() -> Self {
        Self { degrees: 0.0 }
    }
}

impl HueRotate {
    /// Creates a hue rotation.
    pub fn new(degrees: f32) -> Result<Self, ColorEffectError> {
        if !degrees.is_finite() || !(-360.0..=360.0).contains(&degrees) {
            return Err(ColorEffectError::InvalidHueRotate);
        }
        Ok(Self { degrees })
    }

    /// Serializes the angle in radians for the hue shader.
    pub fn parameters(self) -> Vec<u8> {
        color_parameters([self.degrees.to_radians(), 0.0, 0.0, 0.0])
    }
}

/// A fused professional color-grade configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorGrade {
    /// Input/output range and master gamma correction.
    pub levels: Levels,
    /// Photographic exposure adjustment.
    pub exposure: Exposure,
    /// Brightness and contrast adjustment.
    pub brightness_contrast: BrightnessContrast,
    /// Standalone midtone gamma adjustment.
    pub gamma: Gamma,
    /// Temperature and tint correction.
    pub white_balance: WhiteBalance,
    /// Three-way color-wheel correction.
    pub lift_gamma_gain: LiftGammaGain,
    /// Luma-preserving saturation.
    pub saturation: Saturation,
    /// Adaptive saturation.
    pub vibrance: Vibrance,
    /// Hue rotation in degrees.
    pub hue_rotate: HueRotate,
}

impl Default for ColorGrade {
    fn default() -> Self {
        Self {
            levels: Levels::default(),
            exposure: Exposure::new(0.0).expect("zero exposure is valid"),
            brightness_contrast: BrightnessContrast::new(0.0, 1.0)
                .expect("identity brightness and contrast are valid"),
            gamma: Gamma::default(),
            white_balance: WhiteBalance::default(),
            lift_gamma_gain: LiftGammaGain::default(),
            saturation: Saturation::default(),
            vibrance: Vibrance::default(),
            hue_rotate: HueRotate::default(),
        }
    }
}

impl ColorGrade {
    /// Creates a builder initialized with identity corrections.
    pub const fn builder() -> ColorGradeBuilder {
        ColorGradeBuilder {
            grade: Self {
                levels: Levels {
                    input_black: 0.0,
                    input_white: 1.0,
                    gamma: 1.0,
                    output_black: 0.0,
                    output_white: 1.0,
                },
                exposure: Exposure { stops: 0.0 },
                brightness_contrast: BrightnessContrast {
                    brightness: 0.0,
                    contrast: 1.0,
                },
                gamma: Gamma { gamma: 1.0 },
                white_balance: WhiteBalance {
                    temperature_kelvin: 6500.0,
                    tint: 0.0,
                },
                lift_gamma_gain: LiftGammaGain {
                    lift: [0.0; 3],
                    gamma: [1.0; 3],
                    gain: [1.0; 3],
                },
                saturation: Saturation { amount: 1.0 },
                vibrance: Vibrance { amount: 0.0 },
                hue_rotate: HueRotate { degrees: 0.0 },
            },
        }
    }

    /// Serializes the stable 128-byte uniform payload used by the fused shader.
    pub fn parameters(self) -> Vec<u8> {
        let levels = self.levels;
        let lift_gamma_gain = self.lift_gamma_gain;
        color_parameters([
            levels.input_black,
            levels.input_white,
            levels.gamma,
            0.0,
            levels.output_black,
            levels.output_white,
            0.0,
            0.0,
            self.exposure.stops,
            self.brightness_contrast.brightness,
            self.brightness_contrast.contrast,
            self.gamma.gamma,
            self.white_balance.temperature_factor(),
            self.white_balance.tint,
            0.0,
            0.0,
            lift_gamma_gain.lift[0],
            lift_gamma_gain.lift[1],
            lift_gamma_gain.lift[2],
            0.0,
            lift_gamma_gain.gamma[0],
            lift_gamma_gain.gamma[1],
            lift_gamma_gain.gamma[2],
            0.0,
            lift_gamma_gain.gain[0],
            lift_gamma_gain.gain[1],
            lift_gamma_gain.gain[2],
            0.0,
            self.saturation.amount,
            self.vibrance.amount,
            self.hue_rotate.degrees.to_radians(),
            0.0,
        ])
    }
}

/// Builder for a fused color-grade configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorGradeBuilder {
    grade: ColorGrade,
}

/// A normalized RGBA8 three-dimensional lookup table.
#[derive(Clone, Debug, PartialEq)]
pub struct Lut3d {
    size: u32,
    data: Vec<u8>,
    domain_min: [f32; 3],
    domain_max: [f32; 3],
}

/// Transfer function used at the boundary of a color operation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TransferFunction {
    /// Values are already linear-light and need no conversion.
    #[default]
    Linear,
    /// IEC 61966-2-1 sRGB electro-optical transfer function.
    Srgb,
    /// SMPTE ST 2084 perceptual quantizer for HDR mastering up to 10,000 nits.
    Pq,
    /// ARIB STD-B67 hybrid log-gamma transfer function.
    Hlg,
}

/// Explicit conversion at an image-processing boundary.
///
/// RGB values are converted through linear light. Input premultiplied RGB is first
/// unpremultiplied, then the transfer function is decoded; the output transfer function is
/// encoded before the requested output premultiplication is applied. Alpha itself is never
/// transfer-function encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorConversion {
    /// Transfer function used by the input RGB channels.
    pub input_transfer: TransferFunction,
    /// Transfer function written to the output RGB channels.
    pub output_transfer: TransferFunction,
    /// Alpha interpretation of the input pixels.
    pub input_alpha: AlphaMode,
    /// Alpha interpretation of the output pixels.
    pub output_alpha: AlphaMode,
}

impl ColorConversion {
    /// Creates an explicit conversion between two RGBA8 representations.
    pub const fn new(
        input_transfer: TransferFunction,
        output_transfer: TransferFunction,
        input_alpha: AlphaMode,
        output_alpha: AlphaMode,
    ) -> Self {
        Self {
            input_transfer,
            output_transfer,
            input_alpha,
            output_alpha,
        }
    }

    /// Serializes the 16-byte uniform payload used by the conversion shader.
    pub fn parameters(self) -> Vec<u8> {
        [
            self.input_transfer.code(),
            self.output_transfer.code(),
            alpha_mode_code(self.input_alpha),
            alpha_mode_code(self.output_alpha),
        ]
        .into_iter()
        .flat_map(u32::to_ne_bytes)
        .collect()
    }

    /// Applies the conversion to a tightly packed RGBA8 image on the host.
    pub fn apply_rgba8(
        self,
        input: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, ColorEffectError> {
        map_rgba8(input, width, height, |pixel| {
            let alpha_value = pixel[3];
            let mut rgb = [pixel[0], pixel[1], pixel[2]];
            if self.input_alpha == AlphaMode::Premultiplied && alpha_value > 0.0 {
                for channel in &mut rgb {
                    *channel /= alpha_value;
                }
            }
            for channel in &mut rgb {
                *channel = self.input_transfer.decode(*channel);
                *channel = self.output_transfer.encode(*channel);
            }
            if self.output_alpha == AlphaMode::Premultiplied {
                for channel in &mut rgb {
                    *channel *= alpha_value;
                }
            }
            [
                (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                (alpha_value * 255.0).round() as u8,
            ]
        })
    }

    /// Adds a conversion pass and preserves semantic image metadata when present.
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
        let output_image = graph.image_desc(input).map(|image| ImageDesc {
            texture: motionforge_core::TextureDesc::rgba8_2d(
                input_desc.extent.width,
                input_desc.extent.height,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ),
            kind: image.kind,
            color: ColorMetadata {
                color_space: match self.output_transfer {
                    TransferFunction::Linear => ColorSpace::Linear,
                    TransferFunction::Srgb => ColorSpace::Srgb,
                    TransferFunction::Pq | TransferFunction::Hlg => ColorSpace::Rec2020,
                },
                alpha_mode: self.output_alpha,
            },
            channels: image.channels.clone(),
        });
        let output = match output_image {
            Some(image) => graph.create_image(image)?,
            None => graph.create_texture(motionforge_core::TextureDesc::rgba8_2d(
                input_desc.extent.width,
                input_desc.extent.height,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ))?,
        };
        let shader = ShaderId::new("motionforge.color.conversion");
        graph.register_wgsl(shader.clone(), COLOR_CONVERSION_WGSL)?;
        graph.add_compute_pass(ComputePass {
            label: "color conversion".into(),
            shader,
            reads: vec![input],
            writes: vec![output],
            workgroups: [
                input_desc.extent.width.div_ceil(16),
                input_desc.extent.height.div_ceil(16),
                1,
            ],
            parameters: self.parameters(),
        })?;
        Ok(output)
    }
}

fn alpha_mode_code(mode: AlphaMode) -> u32 {
    match mode {
        AlphaMode::Opaque => 0,
        AlphaMode::Straight => 1,
        AlphaMode::Premultiplied => 2,
    }
}

impl TransferFunction {
    /// Converts an encoded normalized value to linear light.
    pub fn decode(self, value: f32) -> f32 {
        match self {
            Self::Linear => value,
            Self::Srgb => {
                if value <= 0.04045 {
                    value / 12.92
                } else {
                    ((value + 0.055) / 1.055).powf(2.4)
                }
            }
            Self::Pq => {
                let m1 = 2610.0 / 16384.0;
                let m2 = 2523.0 / 32.0;
                let c1 = 3424.0 / 4096.0;
                let c2 = 2413.0 / 128.0;
                let c3 = 2392.0 / 128.0;
                let value = value.max(0.0).powf(1.0 / m2);
                (((value - c1).max(0.0)) / (c2 - c3 * value))
                    .max(0.0)
                    .powf(1.0 / m1)
            }
            Self::Hlg => {
                let a = 0.17883277;
                let b = 0.28466892;
                let c = 0.559_910_7;
                if value <= 0.5 {
                    (value * value) / 3.0
                } else {
                    (((value - c) / a).exp() + b) / 12.0
                }
            }
        }
    }

    /// Converts a linear-light value to an encoded normalized value.
    pub fn encode(self, value: f32) -> f32 {
        match self {
            Self::Linear => value,
            Self::Srgb => {
                if value <= 0.0031308 {
                    value * 12.92
                } else {
                    1.055 * value.powf(1.0 / 2.4) - 0.055
                }
            }
            Self::Pq => {
                let m1 = 2610.0 / 16384.0;
                let m2 = 2523.0 / 32.0;
                let c1 = 3424.0 / 4096.0;
                let c2 = 2413.0 / 128.0;
                let c3 = 2392.0 / 128.0;
                let value = value.max(0.0).powf(m1);
                ((c1 + c2 * value) / (1.0 + c3 * value)).powf(m2)
            }
            Self::Hlg => {
                let a = 0.17883277;
                let b = 0.28466892;
                let c = 0.559_910_7;
                if value <= 1.0 / 12.0 {
                    (3.0 * value).sqrt()
                } else {
                    a * (12.0 * value - b).ln() + c
                }
            }
        }
    }

    fn code(self) -> u32 {
        match self {
            Self::Linear => 0,
            Self::Srgb => 1,
            Self::Pq => 2,
            Self::Hlg => 3,
        }
    }
}

impl Lut3d {
    /// Creates an identity LUT of the requested cubic size.
    pub fn identity(size: u32) -> Result<Self, ColorEffectError> {
        validate_lut_size(size)?;
        let mut data = Vec::with_capacity(size as usize * size as usize * size as usize * 4);
        for red in 0..size {
            for green in 0..size {
                for blue in 0..size {
                    data.extend_from_slice(&[
                        scale_lut_coordinate(red, size),
                        scale_lut_coordinate(green, size),
                        scale_lut_coordinate(blue, size),
                        255,
                    ]);
                }
            }
        }
        Ok(Self {
            size,
            data,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
        })
    }

    /// Parses a normalized `.cube` 3D LUT.
    pub fn from_cube_str(source: &str) -> Result<Self, ColorEffectError> {
        let mut size = None;
        let mut values = Vec::new();
        let mut domain_min = [0.0; 3];
        let mut domain_max = [1.0; 3];
        for line in source.lines() {
            let line = line.split('#').next().unwrap_or_default().trim();
            if line.is_empty() {
                continue;
            }
            let mut tokens = line.split_whitespace();
            match tokens.next() {
                Some("TITLE") => continue,
                Some(keyword @ ("DOMAIN_MIN" | "DOMAIN_MAX")) => {
                    let domain = line
                        .split_whitespace()
                        .skip(1)
                        .map(|value| value.parse::<f32>())
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|_| ColorEffectError::InvalidLut)?;
                    if domain.len() != 3 || domain.iter().any(|value| !value.is_finite()) {
                        return Err(ColorEffectError::InvalidLut);
                    }
                    if keyword == "DOMAIN_MIN" {
                        domain_min.copy_from_slice(&domain);
                    } else {
                        domain_max.copy_from_slice(&domain);
                    }
                }
                Some("LUT_3D_SIZE") => {
                    size = tokens.next().and_then(|value| value.parse::<u32>().ok());
                }
                Some(_) => {
                    let channels = line
                        .split_whitespace()
                        .map(|value| value.parse::<f32>())
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|_| ColorEffectError::InvalidLut)?;
                    if channels.len() != 3
                        || channels
                            .iter()
                            .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
                    {
                        return Err(ColorEffectError::InvalidLut);
                    }
                    values.extend_from_slice(&[
                        (channels[0] * 255.0).round() as u8,
                        (channels[1] * 255.0).round() as u8,
                        (channels[2] * 255.0).round() as u8,
                        255,
                    ]);
                }
                None => {}
            }
        }
        let size = size.ok_or(ColorEffectError::InvalidLut)?;
        validate_lut_size(size)?;
        let expected = size as usize * size as usize * size as usize * 4;
        if values.len() != expected {
            return Err(ColorEffectError::InvalidLut);
        }
        if domain_min
            .iter()
            .zip(domain_max.iter())
            .any(|(minimum, maximum)| maximum <= minimum)
        {
            return Err(ColorEffectError::InvalidLut);
        }
        Ok(Self {
            size,
            data: values,
            domain_min,
            domain_max,
        })
    }

    /// Returns the cubic LUT dimension.
    pub const fn size(&self) -> u32 {
        self.size
    }

    /// Returns tightly packed RGBA8 data in `.cube` red-major order.
    pub fn rgba8_data(&self) -> &[u8] {
        &self.data
    }

    /// Returns the input domain declared by the `.cube` file.
    pub fn domain(&self) -> ([f32; 3], [f32; 3]) {
        (self.domain_min, self.domain_max)
    }

    /// Returns the stable uniform payload consumed by the LUT shader.
    pub fn parameters(&self) -> Vec<u8> {
        self.parameters_with_transfer(TransferFunction::Linear, TransferFunction::Linear)
    }

    /// Returns the LUT shader parameters with explicit input and output transfer functions.
    pub fn parameters_with_transfer(
        &self,
        input: TransferFunction,
        output: TransferFunction,
    ) -> Vec<u8> {
        let mut parameters = Vec::with_capacity(48);
        parameters.extend_from_slice(
            &[self.size, input.code(), output.code(), 0]
                .into_iter()
                .flat_map(u32::to_ne_bytes)
                .collect::<Vec<_>>(),
        );
        parameters.extend(
            [
                self.domain_min[0],
                self.domain_min[1],
                self.domain_min[2],
                0.0,
            ]
            .into_iter()
            .flat_map(f32::to_ne_bytes),
        );
        parameters.extend(
            [
                self.domain_max[0],
                self.domain_max[1],
                self.domain_max[2],
                0.0,
            ]
            .into_iter()
            .flat_map(f32::to_ne_bytes),
        );
        parameters
    }

    /// Applies the LUT with trilinear interpolation to a packed RGBA8 image.
    pub fn apply_rgba8(
        &self,
        input: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, ColorEffectError> {
        map_rgb_rgba8(input, width, height, |rgb| self.sample(rgb))
    }

    /// Applies the LUT with explicit transfer-function conversion around the lookup.
    pub fn apply_rgba8_with_transfer(
        &self,
        input: &[u8],
        width: u32,
        height: u32,
        input_transfer: TransferFunction,
        output_transfer: TransferFunction,
    ) -> Result<Vec<u8>, ColorEffectError> {
        map_rgb_rgba8(input, width, height, |rgb| {
            let linear = rgb.map(|value| input_transfer.decode(value));
            self.sample(linear)
                .map(|value| output_transfer.encode(value))
        })
    }

    fn sample(&self, rgb: [f32; 3]) -> [f32; 3] {
        let scale = self.size as f32 - 1.0;
        let normalized: [f32; 3] = std::array::from_fn(|channel| {
            ((rgb[channel] - self.domain_min[channel])
                / (self.domain_max[channel] - self.domain_min[channel]))
                .clamp(0.0, 1.0)
        });
        let position = [
            normalized[2] * scale,
            normalized[1] * scale,
            normalized[0] * scale,
        ];
        let base = position.map(|value| value.floor() as u32);
        let next = base.map(|value| (value + 1).min(self.size - 1));
        let weight = position.map(|value| value.fract());
        let mut result = [0.0; 3];
        for z in 0..2 {
            for y in 0..2 {
                for x in 0..2 {
                    let coordinates = [
                        if x == 0 { base[0] } else { next[0] },
                        if y == 0 { base[1] } else { next[1] },
                        if z == 0 { base[2] } else { next[2] },
                    ];
                    let interpolation = if x == 0 { 1.0 - weight[0] } else { weight[0] }
                        * if y == 0 { 1.0 - weight[1] } else { weight[1] }
                        * if z == 0 { 1.0 - weight[2] } else { weight[2] };
                    let texel = self.texel(coordinates);
                    for channel in 0..3 {
                        result[channel] += texel[channel] * interpolation;
                    }
                }
            }
        }
        result
    }

    fn texel(&self, coordinates: [u32; 3]) -> [f32; 3] {
        let index = ((coordinates[2] * self.size + coordinates[1]) * self.size + coordinates[0])
            as usize
            * 4;
        [
            self.data[index] as f32 / 255.0,
            self.data[index + 1] as f32 / 255.0,
            self.data[index + 2] as f32 / 255.0,
        ]
    }
}

fn validate_lut_size(size: u32) -> Result<(), ColorEffectError> {
    if !(2..=64).contains(&size) {
        return Err(ColorEffectError::InvalidLut);
    }
    Ok(())
}

fn scale_lut_coordinate(value: u32, size: u32) -> u8 {
    (value * 255 / (size - 1)) as u8
}

impl ColorGradeBuilder {
    /// Replaces the levels correction.
    pub const fn levels(mut self, value: Levels) -> Self {
        self.grade.levels = value;
        self
    }

    /// Replaces the exposure correction.
    pub const fn exposure(mut self, value: Exposure) -> Self {
        self.grade.exposure = value;
        self
    }

    /// Replaces the brightness and contrast correction.
    pub const fn brightness_contrast(mut self, value: BrightnessContrast) -> Self {
        self.grade.brightness_contrast = value;
        self
    }

    /// Replaces the standalone gamma correction.
    pub const fn gamma(mut self, value: Gamma) -> Self {
        self.grade.gamma = value;
        self
    }

    /// Replaces the white-balance correction.
    pub const fn white_balance(mut self, value: WhiteBalance) -> Self {
        self.grade.white_balance = value;
        self
    }

    /// Replaces the three-way lift/gamma/gain correction.
    pub const fn lift_gamma_gain(mut self, value: LiftGammaGain) -> Self {
        self.grade.lift_gamma_gain = value;
        self
    }

    /// Replaces the saturation correction.
    pub const fn saturation(mut self, value: Saturation) -> Self {
        self.grade.saturation = value;
        self
    }

    /// Replaces the vibrance correction.
    pub const fn vibrance(mut self, value: Vibrance) -> Self {
        self.grade.vibrance = value;
        self
    }

    /// Replaces the hue rotation correction.
    pub const fn hue_rotate(mut self, value: HueRotate) -> Self {
        self.grade.hue_rotate = value;
        self
    }

    /// Finishes the identity-based color-grade configuration.
    pub const fn build(self) -> ColorGrade {
        self.grade
    }
}

fn color_parameters(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values.into_iter().flat_map(f32::to_ne_bytes).collect()
}

/// Applies levels to a packed RGBA8 image on the host.
pub fn levels_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: Levels,
) -> Result<Vec<u8>, ColorEffectError> {
    map_color_rgba8(input, width, height, |value| {
        let normalized = ((value - config.input_black) / (config.input_white - config.input_black))
            .clamp(0.0, 1.0)
            .powf(1.0 / config.gamma);
        config.output_black + normalized * (config.output_white - config.output_black)
    })
}

/// Applies exposure to a packed RGBA8 image on the host.
pub fn exposure_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: Exposure,
) -> Result<Vec<u8>, ColorEffectError> {
    let multiplier = 2.0_f32.powf(config.stops);
    map_color_rgba8(input, width, height, |value| value * multiplier)
}

/// Applies brightness and contrast to a packed RGBA8 image on the host.
pub fn brightness_contrast_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: BrightnessContrast,
) -> Result<Vec<u8>, ColorEffectError> {
    map_color_rgba8(input, width, height, |value| {
        (value - 0.5) * config.contrast + 0.5 + config.brightness
    })
}

/// Applies standalone gamma to a packed RGBA8 image on the host.
pub fn gamma_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: Gamma,
) -> Result<Vec<u8>, ColorEffectError> {
    map_color_rgba8(input, width, height, |value| value.powf(1.0 / config.gamma))
}

/// Applies white balance to a packed RGBA8 image on the host.
pub fn white_balance_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: WhiteBalance,
) -> Result<Vec<u8>, ColorEffectError> {
    let factor = config.temperature_factor();
    map_rgb_rgba8(input, width, height, |rgb| {
        let tint = config.tint;
        [
            rgb[0] * (1.0 + factor * 0.25 - tint * 0.1),
            rgb[1] * (1.0 + tint * 0.1),
            rgb[2] * (1.0 - factor * 0.25 - tint * 0.1),
        ]
    })
}

/// Applies lift, gamma, and gain to a packed RGBA8 image on the host.
pub fn lift_gamma_gain_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: LiftGammaGain,
) -> Result<Vec<u8>, ColorEffectError> {
    map_rgb_rgba8(input, width, height, |rgb| {
        std::array::from_fn(|index| {
            ((rgb[index] + config.lift[index]).max(0.0) * config.gain[index])
                .powf(1.0 / config.gamma[index])
        })
    })
}

/// Applies saturation to a packed RGBA8 image on the host.
pub fn saturation_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: Saturation,
) -> Result<Vec<u8>, ColorEffectError> {
    map_rgb_rgba8(input, width, height, |rgb| {
        let luma = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
        std::array::from_fn(|index| luma + (rgb[index] - luma) * config.amount)
    })
}

/// Applies adaptive saturation to a packed RGBA8 image on the host.
pub fn vibrance_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: Vibrance,
) -> Result<Vec<u8>, ColorEffectError> {
    map_rgb_rgba8(input, width, height, |rgb| {
        let luma = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
        let saturation = rgb[0].max(rgb[1]).max(rgb[2]) - rgb[0].min(rgb[1]).min(rgb[2]);
        let factor = 1.0 + config.amount * (1.0 - saturation);
        std::array::from_fn(|index| luma + (rgb[index] - luma) * factor)
    })
}

/// Applies hue rotation to a packed RGBA8 image on the host.
pub fn hue_rotate_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: HueRotate,
) -> Result<Vec<u8>, ColorEffectError> {
    let angle = config.degrees.to_radians();
    let sine = angle.sin();
    let cosine = angle.cos();
    map_rgb_rgba8(input, width, height, |rgb| {
        let luma = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
        [
            luma + (rgb[0] - luma) * cosine + (rgb[1] - rgb[2]) * sine * 0.25,
            luma + (rgb[1] - luma) * cosine + (rgb[2] - rgb[0]) * sine * 0.25,
            luma + (rgb[2] - luma) * cosine + (rgb[0] - rgb[1]) * sine * 0.25,
        ]
    })
}

/// Applies the complete fused color grade to a packed RGBA8 image on the host.
pub fn color_grade_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: ColorGrade,
) -> Result<Vec<u8>, ColorEffectError> {
    map_rgb_rgba8(input, width, height, |mut rgb| {
        let levels = config.levels;
        rgb = rgb.map(|value| {
            let normalized = ((value - levels.input_black)
                / (levels.input_white - levels.input_black))
                .clamp(0.0, 1.0)
                .powf(1.0 / levels.gamma);
            levels.output_black + normalized * (levels.output_white - levels.output_black)
        });
        let exposure = 2.0_f32.powf(config.exposure.stops);
        rgb = rgb.map(|value| {
            (value * exposure - 0.5) * config.brightness_contrast.contrast
                + 0.5
                + config.brightness_contrast.brightness
        });
        rgb = rgb.map(|value| value.powf(1.0 / config.gamma.gamma));
        let temperature = config.white_balance.temperature_factor();
        let tint = config.white_balance.tint;
        rgb = [
            rgb[0] * (1.0 + temperature * 0.25 - tint * 0.1),
            rgb[1] * (1.0 + tint * 0.1),
            rgb[2] * (1.0 - temperature * 0.25 - tint * 0.1),
        ];
        let lift_gamma_gain = config.lift_gamma_gain;
        rgb = std::array::from_fn(|index| {
            ((rgb[index] + lift_gamma_gain.lift[index]).max(0.0) * lift_gamma_gain.gain[index])
                .powf(1.0 / lift_gamma_gain.gamma[index])
        });
        let luma = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
        rgb = rgb.map(|value| luma + (value - luma) * config.saturation.amount);
        let saturation = rgb[0].max(rgb[1]).max(rgb[2]) - rgb[0].min(rgb[1]).min(rgb[2]);
        let factor = 1.0 + config.vibrance.amount * (1.0 - saturation);
        rgb = rgb.map(|value| luma + (value - luma) * factor);
        let angle = config.hue_rotate.degrees.to_radians();
        let sine = angle.sin();
        let cosine = angle.cos();
        [
            luma + (rgb[0] - luma) * cosine + (rgb[1] - rgb[2]) * sine * 0.25,
            luma + (rgb[1] - luma) * cosine + (rgb[2] - rgb[0]) * sine * 0.25,
            luma + (rgb[2] - luma) * cosine + (rgb[0] - rgb[1]) * sine * 0.25,
        ]
    })
}

/// Applies a fused color grade followed by a normalized 3D LUT on the host.
pub fn color_grade_with_lut_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: ColorGrade,
    lut: &Lut3d,
) -> Result<Vec<u8>, ColorEffectError> {
    let graded = color_grade_rgba8(input, width, height, config)?;
    lut.apply_rgba8(&graded, width, height)
}

fn map_color_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    transform: impl Fn(f32) -> f32,
) -> Result<Vec<u8>, ColorEffectError> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(ColorEffectError::ImageTooLarge)?;
    if input.len() != expected {
        return Err(ColorEffectError::InputLength {
            expected,
            actual: input.len(),
        });
    }
    let mut output = input.to_vec();
    for pixel in output.as_chunks_mut::<4>().0 {
        for channel in &mut pixel[..3] {
            *channel = (transform(*channel as f32 / 255.0).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    Ok(output)
}

fn map_rgb_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    transform: impl Fn([f32; 3]) -> [f32; 3],
) -> Result<Vec<u8>, ColorEffectError> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(ColorEffectError::ImageTooLarge)?;
    if input.len() != expected {
        return Err(ColorEffectError::InputLength {
            expected,
            actual: input.len(),
        });
    }
    let mut output = input.to_vec();
    for pixel in output.as_chunks_mut::<4>().0 {
        let rgb = [
            pixel[0] as f32 / 255.0,
            pixel[1] as f32 / 255.0,
            pixel[2] as f32 / 255.0,
        ];
        for (channel, value) in transform(rgb).into_iter().enumerate() {
            pixel[channel] = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    Ok(output)
}

fn map_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    transform: impl Fn([f32; 4]) -> [u8; 4],
) -> Result<Vec<u8>, ColorEffectError> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(ColorEffectError::ImageTooLarge)?;
    if input.len() != expected {
        return Err(ColorEffectError::InputLength {
            expected,
            actual: input.len(),
        });
    }
    let mut output = Vec::with_capacity(input.len());
    for pixel in input.as_chunks::<4>().0 {
        output.extend_from_slice(&transform([
            pixel[0] as f32 / 255.0,
            pixel[1] as f32 / 255.0,
            pixel[2] as f32 / 255.0,
            pixel[3] as f32 / 255.0,
        ]));
    }
    Ok(output)
}

/// Errors returned by the color adjustment reference implementations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorEffectError {
    /// The image dimensions exceed host allocation limits.
    ImageTooLarge,
    /// The input slice does not match the declared RGBA8 dimensions.
    InputLength { expected: usize, actual: usize },
    /// Levels parameters are outside normalized ranges or have an invalid ordering.
    InvalidLevels,
    /// Exposure is not finite or exceeds the supported stop range.
    InvalidExposure,
    /// Deflicker target, strength, or measured luminance is invalid.
    InvalidDeflicker,
    /// Brightness or contrast is outside the supported range.
    InvalidBrightnessContrast,
    /// Gamma is not finite or outside the supported range.
    InvalidGamma,
    /// White-balance temperature or tint is outside the supported range.
    InvalidWhiteBalance,
    /// Lift, gamma, or gain is outside the supported range.
    InvalidLiftGammaGain,
    /// Saturation is outside the supported range.
    InvalidSaturation,
    /// Vibrance is outside the supported range.
    InvalidVibrance,
    /// Hue rotation is not finite or exceeds one full turn in either direction.
    InvalidHueRotate,
    /// A 3D LUT is malformed or outside the supported normalized format.
    InvalidLut,
    /// Tone-curve control points are outside normalized monotonic ranges.
    InvalidCurves,
    /// Sharpening amount is outside the supported range.
    InvalidSharpen,
}

impl std::fmt::Display for ColorEffectError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ImageTooLarge => formatter.write_str("image dimensions exceed host limits"),
            Self::InputLength { expected, actual } => {
                write!(
                    formatter,
                    "expected {expected} RGBA8 bytes, received {actual}"
                )
            }
            Self::InvalidLevels => formatter.write_str("levels parameters are invalid"),
            Self::InvalidExposure => formatter.write_str("exposure stops are invalid"),
            Self::InvalidDeflicker => formatter.write_str("deflicker parameters are invalid"),
            Self::InvalidBrightnessContrast => {
                formatter.write_str("brightness or contrast parameters are invalid")
            }
            Self::InvalidGamma => formatter.write_str("gamma is invalid"),
            Self::InvalidWhiteBalance => {
                formatter.write_str("white-balance parameters are invalid")
            }
            Self::InvalidLiftGammaGain => {
                formatter.write_str("lift, gamma, or gain parameters are invalid")
            }
            Self::InvalidSaturation => formatter.write_str("saturation is invalid"),
            Self::InvalidVibrance => formatter.write_str("vibrance is invalid"),
            Self::InvalidHueRotate => formatter.write_str("hue rotation is invalid"),
            Self::InvalidLut => formatter.write_str("3D LUT data is invalid"),
            Self::InvalidCurves => formatter.write_str("tone-curve control points are invalid"),
            Self::InvalidSharpen => formatter.write_str("sharpen amount is invalid"),
        }
    }
}

impl std::error::Error for ColorEffectError {}

/// Applies a separable Gaussian blur to a packed RGBA8 image on the host.
pub fn blur_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: GaussianBlur,
) -> Result<Vec<u8>, BlurError> {
    let extent = Extent::new_2d(width, height);
    let expected = extent
        .element_count()
        .and_then(|pixels| pixels.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
        .ok_or(BlurError::ImageTooLarge)?;
    if input.len() != expected {
        return Err(BlurError::InputLength {
            expected,
            actual: input.len(),
        });
    }

    let weights = config.weights();
    let radius = config.radius as i32;
    let mut horizontal = vec![0_u8; input.len()];
    let mut output = vec![0_u8; input.len()];

    for y in 0..height as i32 {
        for x in 0..width as i32 {
            let pixel = (y * width as i32 + x) as usize * 4;
            for channel in 0..4 {
                let mut value = 0.0;
                for (index, offset) in (-radius..=radius).enumerate() {
                    let sample_x = (x + offset).clamp(0, width as i32 - 1);
                    let sample = (y * width as i32 + sample_x) as usize * 4 + channel;
                    value += input[sample] as f32 * weights[index];
                }
                horizontal[pixel + channel] = value.round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    for y in 0..height as i32 {
        for x in 0..width as i32 {
            let pixel = (y * width as i32 + x) as usize * 4;
            for channel in 0..4 {
                let mut value = 0.0;
                for (index, offset) in (-radius..=radius).enumerate() {
                    let sample_y = (y + offset).clamp(0, height as i32 - 1);
                    let sample = (sample_y * width as i32 + x) as usize * 4 + channel;
                    value += horizontal[sample] as f32 * weights[index];
                }
                output[pixel + channel] = value.round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    Ok(output)
}

/// Applies the host blur reference through a deterministic tiled schedule.
pub fn blur_rgba8_tiled(
    input: &[u8],
    width: u32,
    height: u32,
    config: GaussianBlur,
    tile_shape: TileShape,
    border: BorderPolicy,
) -> Result<Vec<u8>, BlurError> {
    let extent = Extent::new_2d(width, height);
    let expected = extent
        .element_count()
        .and_then(|pixels| pixels.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
        .ok_or(BlurError::ImageTooLarge)?;
    if input.len() != expected {
        return Err(BlurError::InputLength {
            expected,
            actual: input.len(),
        });
    }
    if tile_shape.halo < config.radius {
        return Err(BlurError::InsufficientHalo {
            required: config.radius,
            actual: tile_shape.halo,
        });
    }
    let grid = TileGrid::new(extent, tile_shape).map_err(BlurError::InvalidTileGrid)?;
    let weights = config.weights();
    let radius = config.radius as i32;
    let mut output = vec![0_u8; input.len()];

    for coord in grid.tiles() {
        let window = grid.window(coord).map_err(BlurError::InvalidTileGrid)?;
        for y in window.core.y..window.core.y + window.core.height {
            for x in window.core.x..window.core.x + window.core.width {
                let destination = (y * width + x) as usize * 4;
                for channel in 0..4 {
                    let mut vertical = 0.0;
                    for (index, y_offset) in (-radius..=radius).enumerate() {
                        let sample_y = y as i32 + y_offset;
                        let mut horizontal = 0.0;
                        for (x_index, x_offset) in (-radius..=radius).enumerate() {
                            horizontal += sample_channel(
                                input,
                                width,
                                height,
                                x as i32 + x_offset,
                                sample_y,
                                channel,
                                border,
                            ) * weights[x_index];
                        }
                        vertical += horizontal.round() * weights[index];
                    }
                    output[destination + channel] = vertical.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    Ok(output)
}

fn sample_channel(
    input: &[u8],
    width: u32,
    height: u32,
    x: i32,
    y: i32,
    channel: usize,
    border: BorderPolicy,
) -> f32 {
    let x = map_border_coordinate(x, width as i32, border);
    let y = map_border_coordinate(y, height as i32, border);
    match (x, y) {
        (Some(x), Some(y)) => input[(y as u32 * width + x as u32) as usize * 4 + channel] as f32,
        _ => match border {
            BorderPolicy::Constant(value) => value[channel].clamp(0.0, 1.0) * 255.0,
            _ => 0.0,
        },
    }
}

fn map_border_coordinate(coordinate: i32, size: i32, border: BorderPolicy) -> Option<i32> {
    if coordinate >= 0 && coordinate < size {
        return Some(coordinate);
    }
    match border {
        BorderPolicy::Clamp => Some(coordinate.clamp(0, size - 1)),
        BorderPolicy::Wrap => Some(coordinate.rem_euclid(size)),
        BorderPolicy::Mirror => {
            if size == 1 {
                Some(0)
            } else {
                let period = size * 2 - 2;
                let reflected = coordinate.rem_euclid(period);
                Some(if reflected < size {
                    reflected
                } else {
                    period - reflected
                })
            }
        }
        BorderPolicy::Constant(_) | BorderPolicy::Transparent => None,
    }
}

/// Computes a two-dimensional radix-2 FFT over a row-major complex image.
pub fn fft_2d(input: &[Complex32], width: u32, height: u32) -> Result<Vec<Complex32>, FftError> {
    fft_2d_with_direction(input, width, height, false)
}

/// Computes the normalized inverse two-dimensional radix-2 FFT.
pub fn ifft_2d(input: &[Complex32], width: u32, height: u32) -> Result<Vec<Complex32>, FftError> {
    fft_2d_with_direction(input, width, height, true)
}

fn fft_2d_with_direction(
    input: &[Complex32],
    width: u32,
    height: u32,
    inverse: bool,
) -> Result<Vec<Complex32>, FftError> {
    if width == 0 || height == 0 {
        return Err(FftError::ZeroExtent);
    }
    if !width.is_power_of_two() || !height.is_power_of_two() {
        return Err(FftError::NonPowerOfTwo);
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .ok_or(FftError::InputLength {
            expected: usize::MAX,
            actual: input.len(),
        })?;
    if input.len() != expected {
        return Err(FftError::InputLength {
            expected,
            actual: input.len(),
        });
    }

    let mut output = input.to_vec();
    let width = width as usize;
    let height = height as usize;
    for row in output.chunks_exact_mut(width) {
        fft_1d(row, inverse);
    }

    let mut column = vec![Complex32::default(); height];
    for x in 0..width {
        for y in 0..height {
            column[y] = output[y * width + x];
        }
        fft_1d(&mut column, inverse);
        for y in 0..height {
            output[y * width + x] = column[y];
        }
    }
    Ok(output)
}

fn fft_1d(values: &mut [Complex32], inverse: bool) {
    let length = values.len();
    let mut j = 0;
    for i in 1..length {
        let mut bit = length >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            values.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut block = 2;
    while block <= length {
        let angle = sign * 2.0 * std::f32::consts::PI / block as f32;
        let step = Complex32::new(angle.cos(), angle.sin());
        for start in (0..length).step_by(block) {
            let mut twiddle = Complex32::new(1.0, 0.0);
            for offset in 0..block / 2 {
                let even = values[start + offset];
                let odd = values[start + offset + block / 2];
                let product = Complex32::new(
                    odd.re * twiddle.re - odd.im * twiddle.im,
                    odd.re * twiddle.im + odd.im * twiddle.re,
                );
                values[start + offset] = Complex32::new(even.re + product.re, even.im + product.im);
                values[start + offset + block / 2] =
                    Complex32::new(even.re - product.re, even.im - product.im);
                twiddle = Complex32::new(
                    twiddle.re * step.re - twiddle.im * step.im,
                    twiddle.re * step.im + twiddle.im * step.re,
                );
            }
        }
        block <<= 1;
    }

    if inverse {
        let scale = 1.0 / length as f32;
        for value in values {
            value.re *= scale;
            value.im *= scale;
        }
    }
}

/// Estimates a translation with phase correlation over luminance spectra.
///
/// The dimensions must be powers of two. The returned displacement follows the same convention
/// as [`cross_correlate_rgba8`]: a current frame shifted right by one pixel produces `dx = 1`.
pub fn phase_correlate_rgba8(
    reference: &[u8],
    current: &[u8],
    width: u32,
    height: u32,
) -> Result<TranslationEstimate, MotionError> {
    if width == 0 || height == 0 || !width.is_power_of_two() || !height.is_power_of_two() {
        return Err(MotionError::InvalidFftExtent);
    }
    let extent = Extent::new_2d(width, height);
    let expected = extent
        .element_count()
        .and_then(|pixels| pixels.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
        .ok_or(MotionError::ImageTooLarge)?;
    if reference.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: reference.len(),
        });
    }
    if current.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: current.len(),
        });
    }

    let to_luminance = |pixels: &[u8]| {
        pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| {
                Complex32::new(
                    0.299 * pixel[0] as f32 + 0.587 * pixel[1] as f32 + 0.114 * pixel[2] as f32,
                    0.0,
                )
            })
            .collect::<Vec<_>>()
    };
    let reference_spectrum = fft_2d(&to_luminance(reference), width, height)
        .map_err(|_| MotionError::InvalidFftExtent)?;
    let current_spectrum =
        fft_2d(&to_luminance(current), width, height).map_err(|_| MotionError::InvalidFftExtent)?;
    let cross_power = reference_spectrum
        .iter()
        .zip(current_spectrum.iter())
        .map(|(reference, current)| {
            let product = Complex32::new(
                current.re * reference.re + current.im * reference.im,
                current.im * reference.re - current.re * reference.im,
            );
            let magnitude = (product.re * product.re + product.im * product.im).sqrt();
            if magnitude > f32::EPSILON {
                Complex32::new(product.re / magnitude, product.im / magnitude)
            } else {
                Complex32::default()
            }
        })
        .collect::<Vec<_>>();
    let correlation =
        ifft_2d(&cross_power, width, height).map_err(|_| MotionError::InvalidFftExtent)?;
    let (peak, value) = correlation
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.re.total_cmp(&right.re))
        .map(|(index, value)| (index, value.re))
        .ok_or(MotionError::InvalidFftExtent)?;
    let x = peak % width as usize;
    let y = peak / width as usize;
    let dx = if x <= width as usize / 2 {
        x as i32
    } else {
        x as i32 - width as i32
    };
    let dy = if y <= height as usize / 2 {
        y as i32
    } else {
        y as i32 - height as i32
    };
    Ok(TranslationEstimate {
        dx,
        dy,
        score: value.clamp(0.0, 1.0),
    })
}

/// Extracts a translation estimate from an RGBA32Float correlation-surface readback.
///
/// The real channel is treated as the correlation score. The displacement convention matches
/// [`phase_correlate_rgba8`]: a current frame shifted right by one pixel produces `dx = 1`.
pub fn translation_from_correlation_surface(
    surface: &[u8],
    width: u32,
    height: u32,
) -> Result<TranslationEstimate, MotionError> {
    if width == 0 || height == 0 || !width.is_power_of_two() || !height.is_power_of_two() {
        return Err(MotionError::InvalidFftExtent);
    }
    let pixels = Extent::new_2d(width, height)
        .element_count()
        .ok_or(MotionError::ImageTooLarge)?;
    let expected = pixels
        .checked_mul(PixelFormat::Rgba32Float.bytes_per_texel())
        .ok_or(MotionError::ImageTooLarge)?;
    if surface.len() != expected {
        return Err(MotionError::CorrelationSurfaceLength {
            expected,
            actual: surface.len(),
        });
    }

    let (peak, score) = surface
        .as_chunks::<16>()
        .0
        .iter()
        .enumerate()
        .map(|(index, texel)| {
            (
                index,
                f32::from_ne_bytes(texel[0..4].try_into().expect("RGBA32Float red channel")),
            )
        })
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .ok_or(MotionError::InvalidFftExtent)?;
    let x = peak % width as usize;
    let y = peak / width as usize;
    Ok(TranslationEstimate {
        dx: if x <= width as usize / 2 {
            x as i32
        } else {
            x as i32 - width as i32
        },
        dy: if y <= height as usize / 2 {
            y as i32
        } else {
            y as i32 - height as i32
        },
        score: score.clamp(0.0, 1.0),
    })
}

/// Estimates an integer translation using normalized luminance cross-correlation.
///
/// `dx` and `dy` describe where a reference pixel is found in `current`: a frame shifted one
/// pixel right therefore produces `dx = 1`. This deterministic host implementation is a
/// correctness reference for a future GPU FFT/phase-correlation path.
pub fn cross_correlate_rgba8(
    reference: &[u8],
    current: &[u8],
    width: u32,
    height: u32,
    max_shift: u32,
) -> Result<TranslationEstimate, MotionError> {
    let extent = Extent::new_2d(width, height);
    let expected = extent
        .element_count()
        .and_then(|pixels| pixels.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
        .ok_or(MotionError::ImageTooLarge)?;
    if reference.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: reference.len(),
        });
    }
    if current.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: current.len(),
        });
    }
    if width == 0 || height == 0 || max_shift >= width || max_shift >= height {
        return Err(MotionError::InvalidSearchWindow);
    }

    let luminance = |pixels: &[u8], x: u32, y: u32| {
        let index = ((y * width + x) * 4) as usize;
        0.299 * pixels[index] as f32
            + 0.587 * pixels[index + 1] as f32
            + 0.114 * pixels[index + 2] as f32
    };
    let limit = max_shift as i32;
    let mut best = TranslationEstimate {
        dx: 0,
        dy: 0,
        score: f32::NEG_INFINITY,
    };

    for dy in -limit..=limit {
        for dx in -limit..=limit {
            let x_start = (-dx).max(0) as u32;
            let y_start = (-dy).max(0) as u32;
            let x_end = (width as i32 - dx).min(width as i32) as u32;
            let y_end = (height as i32 - dy).min(height as i32) as u32;
            let sample_count = (x_end - x_start) * (y_end - y_start);
            if sample_count == 0 {
                continue;
            }

            let mut reference_sum = 0.0;
            let mut current_sum = 0.0;
            for y in y_start..y_end {
                for x in x_start..x_end {
                    reference_sum += luminance(reference, x, y);
                    current_sum +=
                        luminance(current, (x as i32 + dx) as u32, (y as i32 + dy) as u32);
                }
            }
            let count = sample_count as f32;
            let reference_mean = reference_sum / count;
            let current_mean = current_sum / count;
            let mut covariance = 0.0;
            let mut reference_variance = 0.0;
            let mut current_variance = 0.0;
            for y in y_start..y_end {
                for x in x_start..x_end {
                    let reference_value = luminance(reference, x, y) - reference_mean;
                    let current_value =
                        luminance(current, (x as i32 + dx) as u32, (y as i32 + dy) as u32)
                            - current_mean;
                    covariance += reference_value * current_value;
                    reference_variance += reference_value * reference_value;
                    current_variance += current_value * current_value;
                }
            }
            let denominator = (reference_variance * current_variance).sqrt();
            let score = if denominator > f32::EPSILON {
                covariance / denominator
            } else if (reference_mean - current_mean).abs() <= f32::EPSILON {
                1.0
            } else {
                0.0
            };
            if score > best.score {
                best = TranslationEstimate { dx, dy, score };
            }
        }
    }

    Ok(best)
}

/// Estimates a dense subpixel motion field with a deterministic Lucas–Kanade reference.
///
/// Border samples and locally singular neighborhoods return zero confidence. Positive `dx`
/// means that the current frame moved right relative to the reference frame.
pub fn dense_optical_flow_rgba8(
    reference: &[u8],
    current: &[u8],
    width: u32,
    height: u32,
    window_radius: u32,
) -> Result<DenseMotionField, MotionError> {
    let extent = Extent::new_2d(width, height);
    let expected = extent
        .element_count()
        .and_then(|pixels| pixels.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
        .ok_or(MotionError::ImageTooLarge)?;
    if reference.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: reference.len(),
        });
    }
    if current.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: current.len(),
        });
    }
    if window_radius == 0
        || width <= window_radius.saturating_mul(2).saturating_add(2)
        || height <= window_radius.saturating_mul(2).saturating_add(2)
    {
        return Err(MotionError::InvalidFlowWindow);
    }

    let luminance = |pixels: &[u8]| {
        pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| {
                0.299 * pixel[0] as f32 + 0.587 * pixel[1] as f32 + 0.114 * pixel[2] as f32
            })
            .collect::<Vec<_>>()
    };
    let reference = luminance(reference);
    let current = luminance(current);
    let mut values = vec![DenseMotionVector::default(); (width * height) as usize];
    dense_optical_flow_region(
        &reference,
        &current,
        width,
        height,
        window_radius,
        FlowRegion {
            x_start: 0,
            x_end: width,
            y_start: 0,
            y_end: height,
        },
        &mut values,
    );
    Ok(DenseMotionField::new(width, height, values))
}

#[derive(Clone, Copy)]
struct FlowRegion {
    x_start: u32,
    x_end: u32,
    y_start: u32,
    y_end: u32,
}

fn dense_optical_flow_region(
    reference: &[f32],
    current: &[f32],
    width: u32,
    height: u32,
    window_radius: u32,
    region: FlowRegion,
    values: &mut [DenseMotionVector],
) {
    let radius = window_radius as i32;
    let border = radius + 1;
    let start_x = region.x_start.max(border as u32) as i32;
    let end_x = region.x_end.min(width.saturating_sub(border as u32)) as i32;
    let start_y = region.y_start.max(border as u32) as i32;
    let end_y = region.y_end.min(height.saturating_sub(border as u32)) as i32;
    for y in start_y..end_y {
        for x in start_x..end_x {
            let mut xx = 0.0;
            let mut xy = 0.0;
            let mut yy = 0.0;
            let mut xt = 0.0;
            let mut yt = 0.0;
            let mut gradient_energy = 0.0;
            for offset_y in -radius..=radius {
                for offset_x in -radius..=radius {
                    let index = |sample_x: i32, sample_y: i32| {
                        (sample_y as u32 * width + sample_x as u32) as usize
                    };
                    let center = index(x + offset_x, y + offset_y);
                    let left = index(x + offset_x - 1, y + offset_y);
                    let right = index(x + offset_x + 1, y + offset_y);
                    let top = index(x + offset_x, y + offset_y - 1);
                    let bottom = index(x + offset_x, y + offset_y + 1);
                    let ix = (reference[right] - reference[left]) * 0.5;
                    let iy = (reference[bottom] - reference[top]) * 0.5;
                    let it = current[center] - reference[center];
                    xx += ix * ix;
                    xy += ix * iy;
                    yy += iy * iy;
                    xt += ix * it;
                    yt += iy * it;
                    gradient_energy += ix * ix + iy * iy;
                }
            }
            let determinant = xx * yy - xy * xy;
            if determinant <= 1.0e-6 {
                continue;
            }
            let dx = (xy * yt - yy * xt) / determinant;
            let dy = (xy * xt - xx * yt) / determinant;
            let confidence =
                (determinant / (gradient_energy * gradient_energy + 1.0e-6)).clamp(0.0, 1.0);
            values[(y as u32 * width + x as u32) as usize] =
                DenseMotionVector { dx, dy, confidence };
        }
    }
}

/// Estimates dense motion through a deterministic tiled Lucas–Kanade schedule.
///
/// Each tile writes only its core region. The tile halo must cover the optical-flow window and
/// the one-pixel gradient stencil, so a halo of at least `window_radius + 1` is required.
/// `border` describes how a backend should materialize missing halo samples; the host reference
/// does not sample outside the image because invalid border estimates have zero confidence.
pub fn dense_optical_flow_rgba8_tiled(
    reference: &[u8],
    current: &[u8],
    width: u32,
    height: u32,
    window_radius: u32,
    tile_shape: TileShape,
    _border: BorderPolicy,
) -> Result<DenseMotionField, MotionError> {
    let extent = Extent::new_2d(width, height);
    let expected = extent
        .element_count()
        .and_then(|pixels| pixels.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
        .ok_or(MotionError::ImageTooLarge)?;
    if reference.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: reference.len(),
        });
    }
    if current.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: current.len(),
        });
    }
    if window_radius == 0
        || width <= window_radius.saturating_mul(2).saturating_add(2)
        || height <= window_radius.saturating_mul(2).saturating_add(2)
        || tile_shape.halo < window_radius.saturating_add(1)
    {
        return Err(MotionError::InvalidFlowWindow);
    }
    let grid = TileGrid::new(extent, tile_shape).map_err(|_| MotionError::InvalidFlowWindow)?;
    let to_luminance = |pixels: &[u8]| {
        pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| {
                0.299 * pixel[0] as f32 + 0.587 * pixel[1] as f32 + 0.114 * pixel[2] as f32
            })
            .collect::<Vec<_>>()
    };
    let reference = to_luminance(reference);
    let current = to_luminance(current);
    let mut values = vec![DenseMotionVector::default(); (width * height) as usize];
    for coord in grid.tiles() {
        let window = grid
            .window(coord)
            .map_err(|_| MotionError::InvalidFlowWindow)?;
        dense_optical_flow_region(
            &reference,
            &current,
            width,
            height,
            window_radius,
            FlowRegion {
                x_start: window.core.x,
                x_end: window.core.x + window.core.width,
                y_start: window.core.y,
                y_end: window.core.y + window.core.height,
            },
            &mut values,
        );
    }
    Ok(DenseMotionField::new(width, height, values))
}

/// Builds a one-pass GPU Lucas–Kanade dense-flow estimate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseOpticalFlow {
    width: u32,
    height: u32,
    window_radius: u32,
}

impl DenseOpticalFlow {
    /// Creates a dense-flow plan for two RGBA8 frames.
    pub fn new(width: u32, height: u32, window_radius: u32) -> Result<Self, MotionError> {
        if window_radius == 0
            || width <= window_radius.saturating_mul(2).saturating_add(2)
            || height <= window_radius.saturating_mul(2).saturating_add(2)
        {
            return Err(MotionError::InvalidFlowWindow);
        }
        Ok(Self {
            width,
            height,
            window_radius,
        })
    }

    /// Adds the GPU dense-flow pass and returns an RGBA32Float `(dx, dy, confidence, 1)` image.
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
        let output = graph.create_texture(TextureDesc::rgba32_float_2d(
            self.width,
            self.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        let shader = ShaderId::new("motionforge.dense_optical_flow");
        graph.register_wgsl(shader.clone(), DENSE_OPTICAL_FLOW_WGSL)?;
        let mut parameters = vec![0_u8; 16];
        parameters[0..4].copy_from_slice(&self.width.to_ne_bytes());
        parameters[4..8].copy_from_slice(&self.height.to_ne_bytes());
        parameters[8..12].copy_from_slice(&self.window_radius.to_ne_bytes());
        graph.add_compute_pass(ComputePass {
            label: "dense optical flow".into(),
            shader,
            reads: vec![reference, current],
            writes: vec![output],
            workgroups: [self.width.div_ceil(16), self.height.div_ceil(16), 1],
            parameters,
        })?;
        Ok(output)
    }
}

/// A translation warp that samples the input at an integer offset from each output pixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TranslationWarp {
    /// Horizontal input sampling offset in pixels.
    pub dx: i32,
    /// Vertical input sampling offset in pixels.
    pub dy: i32,
}

/// A subpixel translation warp using bilinear sampling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BilinearTranslationWarp {
    /// Horizontal input sampling offset in pixels.
    pub dx: f32,
    /// Vertical input sampling offset in pixels.
    pub dy: f32,
}

impl BilinearTranslationWarp {
    /// Creates a bilinear translation warp with transparent black outside the input bounds.
    pub const fn new(dx: f32, dy: f32) -> Self {
        Self { dx, dy }
    }

    /// Encodes the warp as a single RGBA8 compute pass.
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
        let output = graph.create_texture(motionforge_core::TextureDesc::rgba8_2d(
            input_desc.extent.width,
            input_desc.extent.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        graph.register_wgsl(
            ShaderId::new("motionforge.warp.bilinear-translation"),
            WARP_BILINEAR_TRANSLATION_WGSL,
        )?;
        graph.add_compute_pass(ComputePass {
            label: "bilinear translation warp".into(),
            shader: ShaderId::new("motionforge.warp.bilinear-translation"),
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

    /// Serializes dimensions and floating-point offsets for the warp shader.
    pub fn parameters(self, extent: Extent) -> Vec<u8> {
        let mut bytes = vec![0_u8; 16];
        bytes[0..4].copy_from_slice(&extent.width.to_ne_bytes());
        bytes[4..8].copy_from_slice(&extent.height.to_ne_bytes());
        bytes[8..12].copy_from_slice(&self.dx.to_ne_bytes());
        bytes[12..16].copy_from_slice(&self.dy.to_ne_bytes());
        bytes
    }
}

/// A subpixel affine warp using a 2x3 output-to-input transform matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AffineWarp {
    /// First row of the transform: input x from output x and y, plus translation.
    pub x: [f32; 3],
    /// Second row of the transform: input y from output x and y, plus translation.
    pub y: [f32; 3],
}

impl AffineWarp {
    /// Creates an affine warp from two rows of an output-to-input matrix.
    pub const fn new(x: [f32; 3], y: [f32; 3]) -> Self {
        Self { x, y }
    }

    /// Creates an identity transform that preserves the input image.
    pub const fn identity() -> Self {
        Self {
            x: [1.0, 0.0, 0.0],
            y: [0.0, 1.0, 0.0],
        }
    }

    /// Encodes the warp as a single RGBA8 compute pass.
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
        let output = graph.create_texture(motionforge_core::TextureDesc::rgba8_2d(
            input_desc.extent.width,
            input_desc.extent.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        graph.register_wgsl(ShaderId::new("motionforge.warp.affine"), WARP_AFFINE_WGSL)?;
        graph.add_compute_pass(ComputePass {
            label: "affine warp".into(),
            shader: ShaderId::new("motionforge.warp.affine"),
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

    /// Serializes dimensions and the 2x3 output-to-input matrix for the warp shader.
    pub fn parameters(self, extent: Extent) -> Vec<u8> {
        let mut bytes = vec![0_u8; 32];
        bytes[0..4].copy_from_slice(&extent.width.to_ne_bytes());
        bytes[4..8].copy_from_slice(&extent.height.to_ne_bytes());
        for (index, value) in self.x.into_iter().chain(self.y).enumerate() {
            let start = 8 + index * 4;
            bytes[start..start + 4].copy_from_slice(&value.to_ne_bytes());
        }
        bytes
    }
}

/// A projective warp using a 3x3 output-to-input homography matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjectiveWarp {
    /// Homography coefficients in row-major order.
    pub matrix: [f32; 9],
}

impl ProjectiveWarp {
    /// Creates a projective warp after rejecting non-finite or singular coefficients.
    pub fn new(matrix: [f32; 9]) -> Result<Self, MotionError> {
        let warp = Self { matrix };
        warp.validate()?;
        Ok(warp)
    }

    /// Creates the identity projective transform.
    pub const fn identity() -> Self {
        Self {
            matrix: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        }
    }

    fn validate(self) -> Result<(), MotionError> {
        if self.matrix.iter().any(|value| !value.is_finite()) {
            return Err(MotionError::InvalidTransform);
        }
        let determinant = self.matrix[0]
            * (self.matrix[4] * self.matrix[8] - self.matrix[5] * self.matrix[7])
            - self.matrix[1] * (self.matrix[3] * self.matrix[8] - self.matrix[5] * self.matrix[6])
            + self.matrix[2] * (self.matrix[3] * self.matrix[7] - self.matrix[4] * self.matrix[6]);
        if determinant.abs() <= f32::EPSILON {
            return Err(MotionError::InvalidTransform);
        }
        Ok(())
    }

    /// Encodes the projective warp as a single RGBA8 compute pass.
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
        let output = graph.create_texture(motionforge_core::TextureDesc::rgba8_2d(
            input_desc.extent.width,
            input_desc.extent.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        graph.register_wgsl(
            ShaderId::new("motionforge.warp.projective"),
            WARP_PROJECTIVE_WGSL,
        )?;
        graph.add_compute_pass(ComputePass {
            label: "projective warp".into(),
            shader: ShaderId::new("motionforge.warp.projective"),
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

    /// Serializes dimensions and the row-major homography for the warp shader.
    pub fn parameters(self, extent: Extent) -> Vec<u8> {
        let mut bytes = vec![0_u8; 48];
        bytes[0..4].copy_from_slice(&extent.width.to_ne_bytes());
        bytes[4..8].copy_from_slice(&extent.height.to_ne_bytes());
        for (index, value) in self.matrix.into_iter().enumerate() {
            let start = 8 + index * 4;
            bytes[start..start + 4].copy_from_slice(&value.to_ne_bytes());
        }
        bytes
    }
}

impl TranslationWarp {
    /// Creates a translation warp with transparent black outside the input bounds.
    pub const fn new(dx: i32, dy: i32) -> Self {
        Self { dx, dy }
    }

    /// Encodes the warp as a single RGBA8 compute pass.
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
        let output = graph.create_texture(motionforge_core::TextureDesc::rgba8_2d(
            input_desc.extent.width,
            input_desc.extent.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        graph.register_wgsl(
            ShaderId::new("motionforge.warp.translation"),
            WARP_TRANSLATION_WGSL,
        )?;
        graph.add_compute_pass(ComputePass {
            label: "translation warp".into(),
            shader: ShaderId::new("motionforge.warp.translation"),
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

    /// Serializes dimensions and integer offsets for the warp shader.
    pub fn parameters(self, extent: Extent) -> Vec<u8> {
        let mut bytes = vec![0_u8; 16];
        bytes[0..4].copy_from_slice(&extent.width.to_ne_bytes());
        bytes[4..8].copy_from_slice(&extent.height.to_ne_bytes());
        bytes[8..12].copy_from_slice(&self.dx.to_ne_bytes());
        bytes[12..16].copy_from_slice(&self.dy.to_ne_bytes());
        bytes
    }
}

/// Applies an integer translation warp to packed RGBA8 pixels on the host.
pub fn warp_rgba8_translation(
    input: &[u8],
    width: u32,
    height: u32,
    warp: TranslationWarp,
) -> Result<Vec<u8>, MotionError> {
    let extent = Extent::new_2d(width, height);
    let expected = extent
        .element_count()
        .and_then(|pixels| pixels.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
        .ok_or(MotionError::ImageTooLarge)?;
    if input.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: input.len(),
        });
    }
    let mut output = vec![0_u8; input.len()];
    for y in 0..height {
        for x in 0..width {
            let source_x = x as i64 + i64::from(warp.dx);
            let source_y = y as i64 + i64::from(warp.dy);
            if source_x < 0
                || source_x >= i64::from(width)
                || source_y < 0
                || source_y >= i64::from(height)
            {
                continue;
            }
            let source = (source_y as u32 * width + source_x as u32) as usize * 4;
            let destination = (y * width + x) as usize * 4;
            output[destination..destination + 4].copy_from_slice(&input[source..source + 4]);
        }
    }
    Ok(output)
}

/// Applies a subpixel bilinear translation warp to packed RGBA8 pixels on the host.
pub fn warp_rgba8_bilinear_translation(
    input: &[u8],
    width: u32,
    height: u32,
    warp: BilinearTranslationWarp,
) -> Result<Vec<u8>, MotionError> {
    let extent = Extent::new_2d(width, height);
    let expected = extent
        .element_count()
        .and_then(|pixels| pixels.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
        .ok_or(MotionError::ImageTooLarge)?;
    if input.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: input.len(),
        });
    }
    let mut output = vec![0_u8; input.len()];
    for y in 0..height {
        for x in 0..width {
            let source_x = x as f32 + warp.dx;
            let source_y = y as f32 + warp.dy;
            let base_x = source_x.floor() as i64;
            let base_y = source_y.floor() as i64;
            let weight_x = source_x - base_x as f32;
            let weight_y = source_y - base_y as f32;
            let destination = (y * width + x) as usize * 4;
            for channel in 0..4 {
                let top_left = sample_rgba8(input, width, height, base_x, base_y, channel);
                let top_right = sample_rgba8(input, width, height, base_x + 1, base_y, channel);
                let bottom_left = sample_rgba8(input, width, height, base_x, base_y + 1, channel);
                let bottom_right =
                    sample_rgba8(input, width, height, base_x + 1, base_y + 1, channel);
                let top = top_left.mul_add(1.0 - weight_x, top_right * weight_x);
                let bottom = bottom_left.mul_add(1.0 - weight_x, bottom_right * weight_x);
                let value = top.mul_add(1.0 - weight_y, bottom * weight_y);
                output[destination + channel] = (value.clamp(0.0, 255.0) + 0.5) as u8;
            }
        }
    }
    Ok(output)
}

/// Applies a subpixel affine warp to packed RGBA8 pixels on the host.
pub fn warp_rgba8_affine(
    input: &[u8],
    width: u32,
    height: u32,
    warp: AffineWarp,
) -> Result<Vec<u8>, MotionError> {
    let extent = Extent::new_2d(width, height);
    let expected = extent
        .element_count()
        .and_then(|pixels| pixels.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
        .ok_or(MotionError::ImageTooLarge)?;
    if input.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: input.len(),
        });
    }
    let mut output = vec![0_u8; input.len()];
    for y in 0..height {
        for x in 0..width {
            let source_x = warp.x[0] * x as f32 + warp.x[1] * y as f32 + warp.x[2];
            let source_y = warp.y[0] * x as f32 + warp.y[1] * y as f32 + warp.y[2];
            let base_x = source_x.floor() as i64;
            let base_y = source_y.floor() as i64;
            let weight_x = source_x - base_x as f32;
            let weight_y = source_y - base_y as f32;
            let destination = (y * width + x) as usize * 4;
            for channel in 0..4 {
                let value = bilinear_sample_channel(
                    input,
                    width,
                    height,
                    [base_x, base_y],
                    [weight_x, weight_y],
                    channel,
                );
                output[destination + channel] = (value.clamp(0.0, 255.0) + 0.5) as u8;
            }
        }
    }
    Ok(output)
}

/// Applies a projective homography warp to packed RGBA8 pixels on the host.
pub fn warp_rgba8_projective(
    input: &[u8],
    width: u32,
    height: u32,
    warp: ProjectiveWarp,
) -> Result<Vec<u8>, MotionError> {
    warp.validate()?;
    let extent = Extent::new_2d(width, height);
    let expected = extent
        .element_count()
        .and_then(|pixels| pixels.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
        .ok_or(MotionError::ImageTooLarge)?;
    if input.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: input.len(),
        });
    }
    let mut output = vec![0_u8; input.len()];
    for y in 0..height {
        for x in 0..width {
            let denominator =
                warp.matrix[6] * x as f32 + warp.matrix[7] * y as f32 + warp.matrix[8];
            let destination = (y * width + x) as usize * 4;
            if denominator.abs() <= f32::EPSILON {
                continue;
            }
            let source_x = (warp.matrix[0] * x as f32 + warp.matrix[1] * y as f32 + warp.matrix[2])
                / denominator;
            let source_y = (warp.matrix[3] * x as f32 + warp.matrix[4] * y as f32 + warp.matrix[5])
                / denominator;
            let base_x = source_x.floor() as i64;
            let base_y = source_y.floor() as i64;
            let weights = [source_x - base_x as f32, source_y - base_y as f32];
            for channel in 0..4 {
                let value = bilinear_sample_channel(
                    input,
                    width,
                    height,
                    [base_x, base_y],
                    weights,
                    channel,
                );
                output[destination + channel] = (value.clamp(0.0, 255.0) + 0.5) as u8;
            }
        }
    }
    Ok(output)
}

fn bilinear_sample_channel(
    input: &[u8],
    width: u32,
    height: u32,
    base: [i64; 2],
    weights: [f32; 2],
    channel: usize,
) -> f32 {
    let top_left = sample_rgba8(input, width, height, base[0], base[1], channel);
    let top_right = sample_rgba8(input, width, height, base[0] + 1, base[1], channel);
    let bottom_left = sample_rgba8(input, width, height, base[0], base[1] + 1, channel);
    let bottom_right = sample_rgba8(input, width, height, base[0] + 1, base[1] + 1, channel);
    let top = top_left.mul_add(1.0 - weights[0], top_right * weights[0]);
    let bottom = bottom_left.mul_add(1.0 - weights[0], bottom_right * weights[0]);
    top.mul_add(1.0 - weights[1], bottom * weights[1])
}

fn sample_rgba8(input: &[u8], width: u32, height: u32, x: i64, y: i64, channel: usize) -> f32 {
    if x < 0 || y < 0 || x >= i64::from(width) || y >= i64::from(height) {
        return 0.0;
    }
    input[(y as u32 * width + x as u32) as usize * 4 + channel] as f32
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
        let output = graph.create_texture(motionforge_core::TextureDesc::rgba8_2d(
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
    InputLength { expected: usize, actual: usize },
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
    RadiusTooLarge { maximum: u32, actual: u32 },
    /// Sigma must be finite and positive.
    InvalidSigma,
    /// The image dimensions overflowed a host allocation size.
    ImageTooLarge,
    /// The input slice does not match the declared RGBA8 image dimensions.
    InputLength { expected: usize, actual: usize },
    /// The requested tile grid cannot process the image.
    InvalidTileGrid(TileGridError),
    /// The tile halo is smaller than the blur kernel radius.
    InsufficientHalo { required: u32, actual: u32 },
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
mod tests {
    use super::*;

    #[test]
    fn production_shader_assets_are_non_empty_and_have_compute_entry_points() {
        let sources = [
            TEMPORAL_BLEND_WGSL,
            BLEND_WGSL,
            COLOR_CONVERSION_WGSL,
            LEVELS_WGSL,
            EXPOSURE_WGSL,
            BRIGHTNESS_CONTRAST_WGSL,
            GAMMA_WGSL,
            WHITE_BALANCE_WGSL,
            LIFT_GAMMA_GAIN_WGSL,
            SATURATION_WGSL,
            VIBRANCE_WGSL,
            HUE_ROTATE_WGSL,
            COLOR_GRADE_WGSL,
            COLOR_GRADE_LUT_WGSL,
            LUT3D_WGSL,
            WARP_AFFINE_WGSL,
            WARP_PROJECTIVE_WGSL,
            WARP_BILINEAR_TRANSLATION_WGSL,
            WARP_TRANSLATION_WGSL,
            SOBEL_WGSL,
            GAUSSIAN_HORIZONTAL_WGSL,
            GAUSSIAN_VERTICAL_WGSL,
            FFT_STAGE_WGSL,
            FFT_BIT_REVERSE_WGSL,
            PHASE_CORRELATION_LUMA_WGSL,
            PHASE_CORRELATION_CROSS_POWER_WGSL,
            DENSE_OPTICAL_FLOW_WGSL,
        ];
        assert!(
            sources
                .iter()
                .all(|source| !source.trim().is_empty() && source.contains("@compute"))
        );
    }

    #[test]
    fn production_shader_assets_parse_and_validate_as_wgsl() {
        let sources = [
            ("temporal_blend", TEMPORAL_BLEND_WGSL),
            ("temporal_denoise", TEMPORAL_DENOISE_WGSL),
            ("interpolate", INTERPOLATE_WGSL),
            ("blend", BLEND_WGSL),
            ("apply_mask", APPLY_MASK_WGSL),
            ("color_conversion", COLOR_CONVERSION_WGSL),
            ("levels", LEVELS_WGSL),
            ("exposure", EXPOSURE_WGSL),
            ("brightness_contrast", BRIGHTNESS_CONTRAST_WGSL),
            ("gamma", GAMMA_WGSL),
            ("white_balance", WHITE_BALANCE_WGSL),
            ("lift_gamma_gain", LIFT_GAMMA_GAIN_WGSL),
            ("saturation", SATURATION_WGSL),
            ("vibrance", VIBRANCE_WGSL),
            ("hue_rotate", HUE_ROTATE_WGSL),
            ("color_grade", COLOR_GRADE_WGSL),
            ("color_grade_lut", COLOR_GRADE_LUT_WGSL),
            ("lut3d", LUT3D_WGSL),
            ("warp_affine", WARP_AFFINE_WGSL),
            ("warp_projective", WARP_PROJECTIVE_WGSL),
            ("warp_bilinear_translation", WARP_BILINEAR_TRANSLATION_WGSL),
            ("warp_translation", WARP_TRANSLATION_WGSL),
            ("rolling_shutter", ROLLING_SHUTTER_WGSL),
            ("sobel", SOBEL_WGSL),
            ("gaussian_horizontal", GAUSSIAN_HORIZONTAL_WGSL),
            ("gaussian_vertical", GAUSSIAN_VERTICAL_WGSL),
            ("fft_stage", FFT_STAGE_WGSL),
            ("fft_bit_reverse", FFT_BIT_REVERSE_WGSL),
            ("phase_correlation_luma", PHASE_CORRELATION_LUMA_WGSL),
            (
                "phase_correlation_cross_power",
                PHASE_CORRELATION_CROSS_POWER_WGSL,
            ),
            ("dense_optical_flow", DENSE_OPTICAL_FLOW_WGSL),
            ("lens_flare", LENS_FLARE_WGSL),
            ("lens_flare_occluded", LENS_FLARE_OCCLUDED_WGSL),
            ("lens_flare_multi", LENS_FLARE_MULTI_WGSL),
            ("lens_flare_multi_occluded", LENS_FLARE_MULTI_OCCLUDED_WGSL),
            (
                "lens_flare_multi_confidence",
                LENS_FLARE_MULTI_CONFIDENCE_WGSL,
            ),
            (
                "luminance_source_reduction",
                LUMINANCE_SOURCE_REDUCTION_WGSL,
            ),
            ("luminance_source", LUMINANCE_SOURCE_WGSL),
        ];

        for (name, source) in sources {
            let module = naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|error| panic!("WGSL parse failed for {name}: {error}"));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap_or_else(|error| panic!("WGSL validation failed for {name}: {error}"));
        }
    }

    #[test]
    fn color_conversion_round_trips_srgb_and_alpha_modes() {
        let input = [128, 64, 32, 128];
        let to_linear_premultiplied = ColorConversion::new(
            TransferFunction::Srgb,
            TransferFunction::Linear,
            AlphaMode::Straight,
            AlphaMode::Premultiplied,
        );
        let to_srgb_straight = ColorConversion::new(
            TransferFunction::Linear,
            TransferFunction::Srgb,
            AlphaMode::Premultiplied,
            AlphaMode::Straight,
        );
        let intermediate = to_linear_premultiplied.apply_rgba8(&input, 1, 1).unwrap();
        let output = to_srgb_straight.apply_rgba8(&intermediate, 1, 1).unwrap();
        assert_eq!(output[3], input[3]);
        for (actual, expected) in output[..3].iter().zip(input[..3].iter()) {
            assert!((*actual as i16 - *expected as i16).abs() <= 2);
        }
    }

    #[test]
    fn color_conversion_graph_preserves_image_semantics() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_image(ImageDesc::rgba8_color(32, 24).unwrap())
            .unwrap();
        let output = ColorConversion::new(
            TransferFunction::Srgb,
            TransferFunction::Linear,
            AlphaMode::Straight,
            AlphaMode::Premultiplied,
        )
        .add_to_graph(&mut graph, input)
        .unwrap();
        let image = graph.image_desc(output).unwrap();
        assert_eq!(image.color.color_space, ColorSpace::Linear);
        assert_eq!(image.color.alpha_mode, AlphaMode::Premultiplied);
        assert_eq!(graph.finish().unwrap().passes().len(), 1);
    }

    #[test]
    fn blur_preserves_constant_image() {
        let input = vec![128_u8; 4 * 4 * 4];
        let config = GaussianBlur::new(2, 1.0).unwrap();
        let output = blur_rgba8(&input, 4, 4, config).unwrap();
        assert_eq!(output, input);
    }

    #[test]
    fn tiled_blur_matches_full_frame_clamp_reference() {
        let width = 19;
        let height = 13;
        let input = (0..width * height * 4)
            .map(|index| ((index * 17) % 256) as u8)
            .collect::<Vec<_>>();
        let config = GaussianBlur::new(2, 1.0).unwrap();
        let full = blur_rgba8(&input, width, height, config).unwrap();
        let tiled = blur_rgba8_tiled(
            &input,
            width,
            height,
            config,
            TileShape::new(7, 5, 2).unwrap(),
            BorderPolicy::Clamp,
        )
        .unwrap();
        assert_eq!(tiled, full);
    }

    #[test]
    fn tiled_blur_requires_a_kernel_sized_halo() {
        let config = GaussianBlur::new(2, 1.0).unwrap();
        let error = blur_rgba8_tiled(
            &[0; 4 * 4 * 4],
            4,
            4,
            config,
            TileShape::new(2, 2, 1).unwrap(),
            BorderPolicy::Clamp,
        )
        .unwrap_err();
        assert_eq!(
            error,
            BlurError::InsufficientHalo {
                required: 2,
                actual: 1,
            }
        );
    }

    #[test]
    fn workgroups_cover_partial_tiles() {
        let config = GaussianBlur::new(1, 1.0).unwrap();
        assert_eq!(
            config.workgroups(Extent::new_2d(17, 33), [16, 16]),
            [2, 3, 1]
        );
    }

    #[test]
    fn cross_correlation_finds_integer_translation() {
        let width = 8;
        let height = 6;
        let mut reference = vec![0_u8; width * height * 4];
        for y in 0..height {
            for x in 0..width {
                let value = ((x * 31 + y * 17) % 251) as u8;
                reference[(y * width + x) * 4..(y * width + x) * 4 + 4].copy_from_slice(&[
                    value,
                    value / 2,
                    255 - value,
                    255,
                ]);
            }
        }
        let mut current = vec![0_u8; reference.len()];
        for y in 0..height {
            for x in 0..width - 1 {
                let source = (y * width + x) * 4;
                let destination = (y * width + x + 1) * 4;
                current[destination..destination + 4]
                    .copy_from_slice(&reference[source..source + 4]);
            }
        }

        let estimate =
            cross_correlate_rgba8(&reference, &current, width as u32, height as u32, 2).unwrap();
        assert_eq!((estimate.dx, estimate.dy), (1, 0));
        assert!(estimate.score > 0.99);
        assert_eq!(estimate.vector(), MotionVector { dx: 1, dy: 0 });
        assert!(estimate.confidence() > 0.99);
    }

    #[test]
    fn phase_correlation_finds_periodic_translation() {
        let width = 8;
        let height = 8;
        let mut reference = vec![0_u8; width * height * 4];
        for y in 0..height {
            for x in 0..width {
                let value = ((x * 31 + y * 17) % 251) as u8;
                reference[(y * width + x) * 4..(y * width + x) * 4 + 4].copy_from_slice(&[
                    value,
                    value / 2,
                    255 - value,
                    255,
                ]);
            }
        }
        let mut current = vec![0_u8; reference.len()];
        for y in 0..height {
            for x in 0..width {
                let source_x = (x + width - 1) % width;
                let source = (y * width + source_x) * 4;
                let destination = (y * width + x) * 4;
                current[destination..destination + 4]
                    .copy_from_slice(&reference[source..source + 4]);
            }
        }

        let estimate =
            phase_correlate_rgba8(&reference, &current, width as u32, height as u32).unwrap();
        assert_eq!(estimate.vector(), MotionVector { dx: 1, dy: 0 });
        assert!(estimate.confidence() > 0.9);
    }

    #[test]
    fn correlation_surface_readback_extracts_peak_and_validates_shape() {
        let width = 8_u32;
        let height = 8_u32;
        let mut surface = vec![0_u8; (width * height * 16) as usize];
        let peak = ((height * 7 + 1) * 16) as usize;
        surface[peak..peak + 4].copy_from_slice(&0.97_f32.to_ne_bytes());
        let estimate = translation_from_correlation_surface(&surface, width, height).unwrap();

        assert_eq!(estimate.vector(), MotionVector { dx: 1, dy: -1 });
        assert!((estimate.confidence() - 0.97).abs() < f32::EPSILON);
        assert_eq!(
            translation_from_correlation_surface(&surface[..surface.len() - 1], width, height),
            Err(MotionError::CorrelationSurfaceLength {
                expected: surface.len(),
                actual: surface.len() - 1,
            })
        );
    }

    #[test]
    fn dense_optical_flow_estimates_a_small_translation() {
        let width = 32_usize;
        let height = 24_usize;
        let mut reference = vec![0_u8; width * height * 4];
        for y in 0..height {
            for x in 0..width {
                let value = ((x * 19 + y * 37 + (x * y) % 29) % 251) as u8;
                let offset = (y * width + x) * 4;
                reference[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
            }
        }
        let mut current = vec![0_u8; reference.len()];
        for y in 0..height {
            for x in 0..width {
                let source_x = (x + width - 1) % width;
                let source = (y * width + source_x) * 4;
                let destination = (y * width + x) * 4;
                current[destination..destination + 4]
                    .copy_from_slice(&reference[source..source + 4]);
            }
        }

        let field =
            dense_optical_flow_rgba8(&reference, &current, width as u32, height as u32, 3).unwrap();
        let center = field.get(16, 12).unwrap();
        assert_eq!(field.descriptor().extent, Extent::new_2d(32, 24));
        assert!((center.dx - 1.0).abs() < 0.4, "dx was {}", center.dx);
        assert!(center.dy.abs() < 0.4, "dy was {}", center.dy);
        assert!(center.confidence > 0.1);
        assert_eq!(field.get(width as u32, 0), None);
    }

    #[test]
    fn tiled_dense_optical_flow_matches_full_frame_reference() {
        let width = 37_usize;
        let height = 29_usize;
        let mut reference = vec![0_u8; width * height * 4];
        for y in 0..height {
            for x in 0..width {
                let value = ((x * 23 + y * 31 + (x * y) % 41) % 251) as u8;
                let offset = (y * width + x) * 4;
                reference[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
            }
        }
        let mut current = vec![0_u8; reference.len()];
        for y in 0..height {
            for x in 0..width {
                let source_x = (x + width - 1) % width;
                let source = (y * width + source_x) * 4;
                let destination = (y * width + x) * 4;
                current[destination..destination + 4]
                    .copy_from_slice(&reference[source..source + 4]);
            }
        }

        let full = dense_optical_flow_rgba8(&reference, &current, 37, 29, 3).unwrap();
        let tiled = dense_optical_flow_rgba8_tiled(
            &reference,
            &current,
            37,
            29,
            3,
            TileShape::new(11, 9, 4).unwrap(),
            BorderPolicy::Clamp,
        )
        .unwrap();
        assert_eq!(tiled, full);
    }

    #[test]
    fn tiled_dense_optical_flow_requires_gradient_halo() {
        let input = vec![0_u8; 16 * 16 * 4];
        let error = dense_optical_flow_rgba8_tiled(
            &input,
            &input,
            16,
            16,
            3,
            TileShape::new(8, 8, 3).unwrap(),
            BorderPolicy::Clamp,
        )
        .unwrap_err();
        assert_eq!(error, MotionError::InvalidFlowWindow);
    }

    #[test]
    fn dense_motion_reduces_to_a_confidence_weighted_trajectory() {
        let make_field = |dx: f32, dy: f32| {
            DenseMotionField::new(
                2,
                1,
                vec![
                    DenseMotionVector {
                        dx,
                        dy,
                        confidence: 1.0,
                    },
                    DenseMotionVector {
                        dx: 100.0,
                        dy: 100.0,
                        confidence: 0.1,
                    },
                ],
            )
        };
        let trajectory =
            trajectory_from_dense_motion(&[make_field(2.0, 0.5), make_field(1.0, -0.5)], 0.5)
                .unwrap();
        assert_eq!(trajectory.len(), 3);
        assert_eq!(trajectory[1], TrajectoryPoint { x: 2.0, y: 0.5 });
        assert_eq!(trajectory[2], TrajectoryPoint { x: 3.0, y: 0.0 });
    }

    #[test]
    fn gpu_dense_optical_flow_builds_a_two_input_float_field() {
        let mut graph = RenderGraph::new();
        let descriptor =
            TextureDesc::rgba8_2d(32, 24, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
        let reference = graph.import_texture(descriptor).unwrap();
        let current = graph.import_texture(descriptor).unwrap();
        let output = DenseOpticalFlow::new(32, 24, 3)
            .unwrap()
            .add_to_graph(&mut graph, reference, current)
            .unwrap();
        let plan = graph.finish().unwrap();

        assert_eq!(plan.passes().len(), 1);
        assert_eq!(plan.textures().last().unwrap().id, output);
        assert_eq!(
            plan.shader_source(&ShaderId::new("motionforge.dense_optical_flow")),
            Some(DENSE_OPTICAL_FLOW_WGSL)
        );
    }

    #[test]
    fn fft_round_trips_a_two_dimensional_signal() {
        let input = (0..16)
            .map(|index| Complex32::new(index as f32 * 0.25, (index % 3) as f32 - 1.0))
            .collect::<Vec<_>>();
        let spectrum = fft_2d(&input, 4, 4).unwrap();
        let output = ifft_2d(&spectrum, 4, 4).unwrap();

        for (actual, expected) in output.iter().zip(input.iter()) {
            assert!((actual.re - expected.re).abs() < 0.0001);
            assert!((actual.im - expected.im).abs() < 0.0001);
        }
    }

    #[test]
    fn fft_rejects_invalid_shapes_and_lengths() {
        assert_eq!(fft_2d(&[], 0, 4), Err(FftError::ZeroExtent));
        assert_eq!(
            fft_2d(&[Complex32::default(); 9], 3, 3),
            Err(FftError::NonPowerOfTwo)
        );
        assert_eq!(
            fft_2d(&[Complex32::default(); 3], 2, 2),
            Err(FftError::InputLength {
                expected: 4,
                actual: 3,
            })
        );
    }

    #[test]
    fn gpu_fft_builds_separable_radix_two_passes() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba32_float_2d(
                4,
                4,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let output = Fft2d::forward(4, 4)
            .unwrap()
            .add_to_graph(&mut graph, input)
            .unwrap();
        let plan = graph.finish().unwrap();

        assert_eq!(plan.passes().len(), 6);
        assert_eq!(
            plan.shader_source(&ShaderId::new("motionforge.fft.stage")),
            Some(FFT_STAGE_WGSL)
        );
        assert_eq!(plan.textures().last().unwrap().id, output);
        assert!(plan.passes().iter().all(|pass| {
            matches!(pass, motionforge_gpu::Pass::Compute(compute) if
                matches!(compute.parameters.len(), 16 | 32))
        }));
    }

    #[test]
    fn gpu_phase_correlation_builds_the_complete_graph() {
        let mut graph = RenderGraph::new();
        let descriptor =
            TextureDesc::rgba8_2d(4, 4, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
        let reference = graph.import_texture(descriptor).unwrap();
        let current = graph.import_texture(descriptor).unwrap();
        let output = PhaseCorrelation::new(4, 4)
            .unwrap()
            .add_to_graph(&mut graph, reference, current)
            .unwrap();
        let plan = graph.finish().unwrap();

        assert_eq!(plan.passes().len(), 21);
        assert_eq!(plan.textures().last().unwrap().id, output);
        assert!(
            plan.shader_source(&ShaderId::new("motionforge.phase_correlation.cross_power"))
                .is_some()
        );
    }

    #[test]
    fn blur_builds_two_pass_graph() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(motionforge_core::TextureDesc::rgba8_2d(
                32,
                24,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let output = GaussianBlur::new(2, 1.0)
            .unwrap()
            .add_to_graph(&mut graph, input)
            .unwrap();
        let plan = graph.finish().unwrap();

        assert_eq!(plan.passes().len(), 2);
        assert_eq!(plan.textures().last().unwrap().id, output);
        assert!(matches!(
            (&plan.passes()[0], &plan.passes()[1]),
            (
                motionforge_gpu::Pass::Compute(horizontal),
                motionforge_gpu::Pass::Compute(vertical),
            ) if horizontal.label == "gaussian blur horizontal"
                && horizontal.reads == vec![input]
                && horizontal.writes == vec![plan.textures()[1].id]
                && horizontal.shader.as_str() == "motionforge.gaussian.horizontal"
                && horizontal.workgroups == [2, 2, 1]
                && vertical.label == "gaussian blur vertical"
                && vertical.reads == vec![plan.textures()[1].id]
                && vertical.writes == vec![output]
                && vertical.shader.as_str() == "motionforge.gaussian.vertical"
                && vertical.workgroups == [2, 2, 1]
        ));
    }

    #[test]
    fn sobel_detects_a_vertical_edge() {
        let mut input = vec![0_u8; 5 * 5 * 4];
        for y in 0..5 {
            for x in 3..5 {
                input[(y * 5 + x) * 4..(y * 5 + x) * 4 + 3].fill(255);
                input[(y * 5 + x) * 4 + 3] = 255;
            }
        }
        let output = sobel_rgba8(&input, 5, 5).unwrap();
        assert!(output[(2 * 5 + 2) * 4] > 200);
        assert_eq!(output[(2 * 5 + 2) * 4 + 3], input[(2 * 5 + 2) * 4 + 3]);
    }

    #[test]
    fn sobel_builds_one_pass_graph() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(motionforge_core::TextureDesc::rgba8_2d(
                32,
                24,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let output = Sobel.add_to_graph(&mut graph, input).unwrap();
        let plan = graph.finish().unwrap();
        assert_eq!(plan.passes().len(), 1);
        let motionforge_gpu::Pass::Compute(pass) = &plan.passes()[0] else {
            panic!("Sobel must emit a compute pass");
        };
        assert_eq!(pass.label, "sobel gradient");
        assert_eq!(pass.reads, vec![input]);
        assert_eq!(pass.writes, vec![output]);
        assert_eq!(pass.shader.as_str(), "motionforge.sobel.gradient");
        assert_eq!(pass.workgroups, [2, 2, 1]);
        assert_eq!(pass.parameters, Sobel.parameters(Extent::new_2d(32, 24)));
    }

    #[test]
    fn translation_warp_samples_with_transparent_border() {
        let input = vec![1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255];
        let output = warp_rgba8_translation(&input, 2, 2, TranslationWarp::new(1, 0)).unwrap();
        assert_eq!(
            output,
            vec![4, 5, 6, 255, 0, 0, 0, 0, 10, 11, 12, 255, 0, 0, 0, 0,]
        );
    }

    #[test]
    fn translation_warp_builds_one_pass_graph() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(motionforge_core::TextureDesc::rgba8_2d(
                17,
                24,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let output = TranslationWarp::new(-2, 3)
            .add_to_graph(&mut graph, input)
            .unwrap();
        let plan = graph.finish().unwrap();
        assert_eq!(plan.passes().len(), 1);
        assert!(matches!(
            &plan.passes()[0],
            motionforge_gpu::Pass::Compute(pass) if pass.workgroups == [2, 2, 1]
        ));
        assert_eq!(plan.textures().last().unwrap().id, output);
        assert_eq!(
            plan.shader_source(&ShaderId::new("motionforge.warp.translation")),
            Some(WARP_TRANSLATION_WGSL)
        );
    }

    #[test]
    fn bilinear_translation_warp_interpolates_and_uses_transparent_border() {
        let input = vec![0, 0, 0, 255, 100, 100, 100, 255];
        let output =
            warp_rgba8_bilinear_translation(&input, 2, 1, BilinearTranslationWarp::new(0.5, 0.0))
                .unwrap();
        assert_eq!(output, vec![50, 50, 50, 255, 50, 50, 50, 128]);
    }

    #[test]
    fn bilinear_translation_warp_builds_one_pass_graph() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(motionforge_core::TextureDesc::rgba8_2d(
                17,
                24,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let output = BilinearTranslationWarp::new(0.25, -1.5)
            .add_to_graph(&mut graph, input)
            .unwrap();
        let plan = graph.finish().unwrap();
        assert_eq!(plan.passes().len(), 1);
        assert!(matches!(
            &plan.passes()[0],
            motionforge_gpu::Pass::Compute(pass) if pass.workgroups == [2, 2, 1]
        ));
        assert_eq!(plan.textures().last().unwrap().id, output);
        assert_eq!(
            plan.shader_source(&ShaderId::new("motionforge.warp.bilinear-translation")),
            Some(WARP_BILINEAR_TRANSLATION_WGSL)
        );
    }

    #[test]
    fn affine_warp_identity_preserves_pixels() {
        let input = vec![1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255];
        assert_eq!(
            warp_rgba8_affine(&input, 2, 2, AffineWarp::identity()).unwrap(),
            input
        );
    }

    #[test]
    fn affine_warp_builds_one_pass_graph() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(motionforge_core::TextureDesc::rgba8_2d(
                17,
                24,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let output = AffineWarp::new([1.0, 0.0, 0.25], [0.0, 1.0, -1.5])
            .add_to_graph(&mut graph, input)
            .unwrap();
        let plan = graph.finish().unwrap();
        assert_eq!(plan.passes().len(), 1);
        assert_eq!(plan.textures().last().unwrap().id, output);
        assert_eq!(
            plan.shader_source(&ShaderId::new("motionforge.warp.affine")),
            Some(WARP_AFFINE_WGSL)
        );
    }

    #[test]
    fn projective_warp_identity_preserves_pixels() {
        let input = vec![1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255];
        assert_eq!(
            warp_rgba8_projective(&input, 2, 2, ProjectiveWarp::identity()).unwrap(),
            input
        );
        assert!(ProjectiveWarp::new([0.0; 9]).is_err());
    }

    #[test]
    fn projective_warp_builds_one_pass_graph() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(motionforge_core::TextureDesc::rgba8_2d(
                17,
                24,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let output = ProjectiveWarp::new([1.0, 0.0, 0.25, 0.0, 1.0, -1.5, 0.001, 0.0, 1.0])
            .unwrap()
            .add_to_graph(&mut graph, input)
            .unwrap();
        let plan = graph.finish().unwrap();
        assert_eq!(plan.passes().len(), 1);
        assert_eq!(plan.textures().last().unwrap().id, output);
        assert_eq!(
            plan.shader_source(&ShaderId::new("motionforge.warp.projective")),
            Some(WARP_PROJECTIVE_WGSL)
        );
    }

    #[test]
    fn temporal_blend_validates_weight_and_blends_rgba8_pixels() {
        assert!(TemporalBlend::new(-0.1).is_err());
        assert!(TemporalBlend::new(f32::NAN).is_err());
        let config = TemporalBlend::new(0.25).unwrap();
        let current = [100, 50, 0, 255];
        let history = [0, 50, 100, 255];

        assert_eq!(
            temporal_blend_rgba8(&current, &history, 1, 1, config).unwrap(),
            vec![75, 50, 25, 255]
        );
    }

    #[test]
    fn temporal_blend_rejects_invalid_input_lengths() {
        let config = TemporalBlend::new(0.5).unwrap();
        assert_eq!(
            temporal_blend_rgba8(&[0; 3], &[0; 4], 1, 1, config),
            Err(TemporalError::InputLength {
                expected: 4,
                actual: 3
            })
        );
        assert_eq!(
            temporal_blend_rgba8(&[0; 4], &[0; 3], 1, 1, config),
            Err(TemporalError::InputLength {
                expected: 4,
                actual: 3
            })
        );
    }

    #[test]
    fn temporal_denoise_rejects_outliers_and_interpolates_between_frames() {
        let denoise = TemporalDenoise::new(0.5, 0.1).unwrap();
        assert_eq!(
            temporal_denoise_rgba8(&[100, 100, 100, 255], &[90, 90, 90, 255], 1, 1, denoise)
                .unwrap(),
            vec![95, 95, 95, 255]
        );
        assert_eq!(
            temporal_denoise_rgba8(&[255, 0, 0, 255], &[0, 255, 0, 255], 1, 1, denoise).unwrap(),
            vec![255, 0, 0, 255]
        );
        let interpolation = FrameInterpolation::new(0.25).unwrap();
        assert_eq!(
            interpolate_rgba8(&[0, 20, 40, 255], &[100, 60, 20, 255], 1, 1, interpolation).unwrap(),
            vec![25, 30, 35, 255]
        );
    }

    #[test]
    fn trajectory_smoothing_is_centered_and_validates_samples() {
        let samples = [
            TrajectoryPoint { x: 0.0, y: 0.0 },
            TrajectoryPoint { x: 3.0, y: 6.0 },
            TrajectoryPoint { x: 6.0, y: 12.0 },
        ];
        assert_eq!(
            smooth_trajectory(&samples, 1).unwrap(),
            vec![
                TrajectoryPoint { x: 1.5, y: 3.0 },
                TrajectoryPoint { x: 3.0, y: 6.0 },
                TrajectoryPoint { x: 4.5, y: 9.0 },
            ]
        );
        assert_eq!(
            smooth_trajectory(&samples, 0),
            Err(TrajectoryError::ZeroRadius)
        );
        assert_eq!(
            smooth_trajectory(
                &[TrajectoryPoint {
                    x: f32::INFINITY,
                    y: 0.0,
                }],
                1,
            ),
            Err(TrajectoryError::NonFiniteSample)
        );
    }

    #[test]
    fn stabilization_corrections_target_the_smoothed_path() {
        let samples = [
            TrajectoryPoint { x: 0.0, y: 0.0 },
            TrajectoryPoint { x: 3.0, y: 6.0 },
            TrajectoryPoint { x: 6.0, y: 12.0 },
        ];
        let config = StabilizationConfig::new(1).unwrap();
        assert_eq!(
            stabilization_corrections(&samples, config).unwrap(),
            vec![
                TrajectoryPoint { x: 1.5, y: 3.0 },
                TrajectoryPoint { x: 0.0, y: 0.0 },
                TrajectoryPoint { x: -1.5, y: -3.0 },
            ]
        );
        assert_eq!(
            StabilizationConfig::new(0),
            Err(TrajectoryError::ZeroRadius)
        );
    }

    #[test]
    fn stabilization_transform_encodes_centered_zoom_and_correction() {
        let transform = StabilizationTransform::new(
            TrajectoryPoint { x: 2.0, y: -3.0 },
            StabilizationCrop::Zoom(2.0),
        )
        .unwrap();
        let affine = transform.affine(Extent::new_2d(100, 80));
        assert_eq!(affine.x, [0.5, 0.0, 23.0]);
        assert_eq!(affine.y, [0.0, 0.5, 23.0]);
        assert_eq!(
            StabilizationTransform::new(TrajectoryPoint::default(), StabilizationCrop::Zoom(0.0)),
            Err(TrajectoryError::InvalidZoom)
        );
    }

    #[test]
    fn deflicker_exposure_moves_measured_luminance_toward_target() {
        let config = Deflicker::new(0.5, 1.0).unwrap();
        let exposure = config.exposure(0.25).unwrap();
        assert!((exposure.stops - 1.0).abs() < f32::EPSILON);
        assert_eq!(
            Deflicker::new(1.1, 1.0),
            Err(ColorEffectError::InvalidDeflicker)
        );
    }

    #[test]
    fn rolling_shutter_reference_preserves_center_row_and_validates_model() {
        let config = RollingShutterCorrection::new(2.0, 0.0, 1.0).unwrap();
        let input = (0..12_u8)
            .flat_map(|value| [value, value, value, 255])
            .collect::<Vec<_>>();
        let output = rolling_shutter_rgba8(&input, 4, 3, config).unwrap();
        assert_eq!(&output[16..20], &input[16..20]);
        assert!(RollingShutterCorrection::new(0.0, 0.0, 2.0).is_err());
    }

    #[test]
    fn blend_reference_matches_basic_modes_and_alpha_compositing() {
        let background = [64, 128, 192, 255];
        let foreground = [128, 64, 32, 255];
        assert_eq!(
            blend_rgba8(
                &background,
                &foreground,
                1,
                1,
                Blend::new(BlendMode::Multiply, 1.0).unwrap(),
            )
            .unwrap(),
            vec![32, 32, 24, 255]
        );
        assert_eq!(
            blend_rgba8(
                &background,
                &foreground,
                1,
                1,
                Blend::new(BlendMode::Screen, 0.0).unwrap(),
            )
            .unwrap(),
            background
        );

        let translucent = [255, 0, 0, 128];
        let result = blend_rgba8(
            &[0, 0, 255, 255],
            &translucent,
            1,
            1,
            Blend::new(BlendMode::Normal, 1.0).unwrap(),
        )
        .unwrap();
        assert_eq!(result[3], 255);
        assert!(result[0] > 120 && result[2] > 120);
    }

    #[test]
    fn hsl_conversion_round_trips_primary_colors() {
        assert_eq!(super::blend::hsl_to_rgb((0.0, 1.0, 0.5)), [1.0, 0.0, 0.0]);
        assert_eq!(
            super::blend::hsl_to_rgb((1.0 / 3.0, 1.0, 0.5)),
            [0.0, 1.0, 0.0]
        );
        assert_eq!(
            super::blend::hsl_to_rgb((2.0 / 3.0, 1.0, 0.5)),
            [0.0, 0.0, 1.0]
        );
    }

    #[test]
    fn dissolve_reference_is_deterministic_and_opacity_sensitive() {
        let background = (0..16).flat_map(|_| [0, 0, 0, 255]).collect::<Vec<_>>();
        let foreground = (0..16)
            .flat_map(|_| [255, 255, 255, 255])
            .collect::<Vec<_>>();
        let sparse = blend_rgba8(
            &background,
            &foreground,
            4,
            4,
            Blend::new(BlendMode::Dissolve, 0.25).unwrap(),
        )
        .unwrap();
        let dense = blend_rgba8(
            &background,
            &foreground,
            4,
            4,
            Blend::new(BlendMode::Dissolve, 0.75).unwrap(),
        )
        .unwrap();
        assert_eq!(
            sparse,
            blend_rgba8(
                &background,
                &foreground,
                4,
                4,
                Blend::new(BlendMode::Dissolve, 0.25).unwrap(),
            )
            .unwrap()
        );
        assert!(
            sparse
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|pixel| pixel[0] == 255)
                .count()
                <= dense
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|pixel| pixel[0] == 255)
                    .count()
        );
    }

    #[test]
    fn blend_rejects_invalid_opacity_and_builds_one_graph_pass() {
        assert_eq!(
            Blend::new(BlendMode::Screen, f32::NAN),
            Err(BlendError::InvalidOpacity)
        );
        let mut graph = RenderGraph::new();
        let background = graph
            .import_texture(TextureDesc::rgba8_2d(
                17,
                9,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let foreground = graph
            .import_texture(TextureDesc::rgba8_2d(17, 9, TextureUsage::SAMPLED))
            .unwrap();
        let output = Blend::new(BlendMode::Overlay, 0.75)
            .unwrap()
            .add_to_graph(&mut graph, background, foreground)
            .unwrap();
        let plan = graph.finish().unwrap();
        assert_eq!(plan.passes().len(), 1);
        assert_eq!(plan.textures().last().unwrap().id, output);
        assert_eq!(
            plan.shader_source(&ShaderId::new("motionforge.blend")),
            Some(BLEND_WGSL)
        );
    }
}
