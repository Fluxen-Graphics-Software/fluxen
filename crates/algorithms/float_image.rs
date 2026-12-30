//! Scene-linear straight RGBA32Float operations on a shared pixel grid.
//!
//! The caller supplies finite inputs and handles overflow on readback. For
//! compositing and motion, every input alpha must be within [0, 1]. The graph
//! validates resource descriptors, not the pixel values or color metadata.

use super::{ComputePass, GraphError, PixelFormat, ProjectiveWarp, RenderGraph, ResourceDimension};
use super::{ShaderId, TextureId, TextureUsage};
use fluxen_gpu::GraphNode;

/// Estimate the logical payload in bytes for one equal-extent RGBA32Float branch.
///
/// Count each distinct input once and each image pass once. The estimate includes
/// three packed planes per input, one per pass, one output, a 256-byte-row-aligned
/// transfer per input and output, and 256 bytes of uniforms per pass. This is a
/// planning model for a staged branch, independent of actual allocator residency.
/// Codec scratch, metadata, cached images and backend overhead are outside it.
///
/// Returns `None` for a zero dimension, zero input or pass count, or arithmetic
/// overflow. Use a separate single-file path when no graph pass is needed.
pub fn rgba32f_branch_payload_bytes(
    width: u32,
    height: u32,
    sources: u64,
    passes: u64,
) -> Option<u64> {
    if width == 0 || height == 0 || sources == 0 || passes == 0 {
        return None;
    }
    let row = u64::from(width).checked_mul(PixelFormat::Rgba32Float.bytes_per_pixel() as u64)?;
    let rows = u64::from(height);
    let plane = row.checked_mul(rows)?;
    let padded_row = row.div_ceil(256).checked_mul(256)?;
    let transfer = padded_row.checked_mul(rows)?;
    let planes = sources
        .checked_mul(3)?
        .checked_add(passes)?
        .checked_add(1)?;
    let packed = plane.checked_mul(planes)?;
    let transfers = transfer.checked_mul(sources.checked_add(1)?)?;
    let uniforms = passes.checked_mul(256)?;
    packed.checked_add(transfers)?.checked_add(uniforms)
}

/// A rejected float control, projection or resource.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FloatImageError {
    /// Exposure must be finite and in [-3, 3] stops.
    InvalidStops,
    /// A float grade offset, gain or gamma is invalid.
    InvalidGrade,
    /// Opacity must be finite and in [0, 1].
    InvalidOpacity,
    /// The sampling map is unsafe for the supplied raster.
    InvalidProjection,
    /// The named input differs from the expected raster extent.
    ExtentMismatch {
        /// Texture incompatible with the operation.
        texture: TextureId,
    },
    /// An input or graph operation failed.
    Graph(GraphError),
}

impl std::fmt::Display for FloatImageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidStops => f.write_str("Expected -3 to +3 stops"),
            Self::InvalidGrade => {
                f.write_str("Expected RGB offsets and gains from -8 to 8 and gamma from 0.01 to 8")
            }
            Self::InvalidOpacity => f.write_str("Expected opacity from 0 to 1"),
            Self::InvalidProjection => f.write_str("Unsafe float sampling projection"),
            Self::ExtentMismatch { texture } => write!(f, "Unexpected extent for {texture:?}"),
            Self::Graph(error) => write!(f, "Float graph error: {error}"),
        }
    }
}

impl std::error::Error for FloatImageError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Graph(error) => Some(error),
            _ => None,
        }
    }
}

impl From<GraphError> for FloatImageError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
}

/// Multiply scene-linear RGB by two raised to the exposure in stops.
/// Preserve alpha and hidden RGB without clipping negative or HDR values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloatExposure {
    gain: f32,
}

impl FloatExposure {
    /// Create an exposure operation.
    ///
    /// # Errors
    ///
    /// Returns [FloatImageError::InvalidStops] outside the finite range [-3, 3].
    pub fn new(stops: f32) -> Result<Self, FloatImageError> {
        if !(-3.0..=3.0).contains(&stops) {
            return Err(FloatImageError::InvalidStops);
        }
        Ok(Self { gain: stops.exp2() })
    }

    /// Attach one same-size float exposure pass.
    ///
    /// # Errors
    ///
    /// Reject an invalid resource or graph failure without partial attachment.
    pub fn add_to_graph(
        &self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, FloatImageError> {
        graph.attach(FloatPass {
            shader: "fluxen.float-exposure.v1",
            source: include_str!("shaders/float_exposure.wgsl"),
            reads: vec![input],
            extent: None,
            parameters: [self.gain, 0., 0., 0.].map(f32::to_ne_bytes).concat(),
        })
    }
}

/// Independent RGB grading on straight scene-linear RGBA32Float pixels.
///
/// For each channel, apply offset then gain and raise the magnitude to the
/// reciprocal gamma, restoring the sign. Zero gain produces zero. Gamma one
/// keeps the affine result. Alpha passes through unchanged, including when the
/// pixel is transparent. RGB remains signed and unclipped.
///
/// The caller supplies finite inputs and checks readback for overflow. Valid
/// controls alone cannot guarantee finite results for every HDR input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloatGrade {
    offset: [f32; 3],
    gain: [f32; 3],
    gamma: [f32; 3],
}

impl FloatGrade {
    /// Construct the grade in RGB order. Identity uses zero offset, unit gain
    /// and unit gamma on all three channels.
    ///
    /// # Errors
    ///
    /// Returns [FloatImageError::InvalidGrade] unless all controls are finite,
    /// each offset and gain is in [-8, 8] and each gamma is in [0.01, 8].
    pub fn new(offset: [f32; 3], gain: [f32; 3], gamma: [f32; 3]) -> Result<Self, FloatImageError> {
        if offset
            .iter()
            .chain(&gain)
            .any(|value| !(-8.0..=8.0).contains(value))
            || gamma.iter().any(|value| !(0.01..=8.0).contains(value))
        {
            return Err(FloatImageError::InvalidGrade);
        }
        Ok(Self {
            offset,
            gain,
            gamma,
        })
    }

    /// Attach one same-size float grade pass with offset, gain and gamma uniforms.
    ///
    /// # Errors
    ///
    /// Rejects invalid resources or graph failures using the float pass contract.
    pub fn add_to_graph(
        &self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, FloatImageError> {
        let parameters = [self.offset, self.gain, self.gamma]
            .into_iter()
            .flat_map(|[r, g, b]| [r, g, b, 0.0])
            .flat_map(f32::to_ne_bytes)
            .collect();
        graph.attach(FloatPass {
            shader: "fluxen.float-grade.v1",
            source: include_str!("shaders/float_grade.wgsl"),
            reads: vec![input],
            extent: None,
            parameters,
        })
    }
}

/// Composite straight foreground over background with matte and optional holdout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloatOver {
    opacity: f32,
}

impl FloatOver {
    /// Create a masked over operation.
    ///
    /// # Errors
    ///
    /// Returns [FloatImageError::InvalidOpacity] outside the finite range [0, 1].
    pub fn new(opacity: f32) -> Result<Self, FloatImageError> {
        if !(0.0..=1.0).contains(&opacity) {
            return Err(FloatImageError::InvalidOpacity);
        }
        Ok(Self { opacity })
    }

    /// Attach a same-size over pass. Only matte and holdout alpha participate.
    /// Foreground coverage is alpha times opacity times matte times one minus
    /// holdout. Background coverage is its alpha times the uncovered fraction.
    /// Return straight RGB, with transparent black for zero total coverage.
    ///
    /// # Errors
    ///
    /// Reject invalid resources, mismatched extents or graph failures atomically.
    pub fn add_to_graph(
        &self,
        graph: &mut RenderGraph,
        foreground: TextureId,
        background: TextureId,
        matte: TextureId,
        holdout: Option<TextureId>,
    ) -> Result<TextureId, FloatImageError> {
        let enabled = if holdout.is_some() { 1. } else { 0. };
        graph.attach(FloatPass {
            shader: "fluxen.float-over.v1",
            source: include_str!("shaders/float_over.wgsl"),
            reads: vec![foreground, background, matte, holdout.unwrap_or(matte)],
            extent: None,
            parameters: [self.opacity, enabled, 0., 0.]
                .map(f32::to_ne_bytes)
                .concat(),
        })
    }
}

/// Sample the reference image at the inverse projection of each current pixel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloatPlanarPin {
    warp: ProjectiveWarp,
    extent: [u32; 2],
}

impl FloatPlanarPin {
    /// Use a current-to-reference homography in integer pixel-center coordinates.
    /// The first center is (0, 0). Use the same extent for both images.
    ///
    /// # Errors
    ///
    /// Reject nonfinite or unsafe projections, including poles across the raster,
    /// nonpositive orientation, invalid dimensions and unrepresentable taps.
    pub fn new(warp: ProjectiveWarp, extent: [u32; 2]) -> Result<Self, FloatImageError> {
        let scale = f64::from(warp.matrix[8]);
        if !scale.is_finite() || scale == 0. {
            return Err(FloatImageError::InvalidProjection);
        }
        let warp = ProjectiveWarp {
            matrix: warp.matrix.map(|v| (f64::from(v) / scale) as f32),
        };
        warp.check_raster(extent)
            .map_err(|_| FloatImageError::InvalidProjection)?;
        Ok(Self { warp, extent })
    }

    /// Attach one bilinear pass. Interpolate associated values with transparent
    /// black outside the image. Return straight RGB or black at zero alpha.
    ///
    /// # Errors
    ///
    /// Reject invalid resources, mismatched extents or graph failures atomically.
    pub fn add_to_graph(
        &self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, FloatImageError> {
        let parameters = self
            .warp
            .matrix
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|row| [row[0], row[1], row[2], 0.])
            .flat_map(f32::to_ne_bytes)
            .collect();
        graph.attach(FloatPass {
            shader: "fluxen.float-planar-pin.v1",
            source: include_str!("shaders/float_planar_pin.wgsl"),
            reads: vec![input],
            extent: Some(self.extent),
            parameters,
        })
    }
}

struct FloatPass {
    shader: &'static str,
    source: &'static str,
    reads: Vec<TextureId>,
    extent: Option<[u32; 2]>,
    parameters: Vec<u8>,
}

impl GraphNode for FloatPass {
    type Output = TextureId;
    type Error = FloatImageError;

    fn attach(self, graph: &mut RenderGraph) -> Result<TextureId, FloatImageError> {
        let mut expected = self.extent;
        for &texture in &self.reads {
            let desc = graph
                .texture_desc(texture)
                .ok_or(GraphError::UnknownTexture { texture })?;
            if desc.format != PixelFormat::Rgba32Float
                || desc.dimension != ResourceDimension::D2
                || desc.mip_levels != 1
                || desc.array_layers != 1
            {
                return Err(GraphError::UnsupportedTextureFormat { texture }.into());
            }
            if !desc.usage.contains(TextureUsage::SAMPLED) {
                return Err(GraphError::MissingTextureUsage {
                    texture,
                    required: TextureUsage::SAMPLED,
                }
                .into());
            }
            let size = [desc.extent.width, desc.extent.height];
            if *expected.get_or_insert(size) != size {
                return Err(FloatImageError::ExtentMismatch { texture });
            }
        }
        let [width, height] = expected.expect("each float pass has a source");
        let shader = ShaderId::new(self.shader);
        graph.register_wgsl(shader.clone(), self.source)?;
        let output = graph.create_texture(super::TextureDesc::rgba32_float_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
        ))?;
        graph.add_compute_pass(ComputePass {
            label: self.shader.into(),
            shader,
            reads: self.reads,
            writes: vec![output],
            parameters: self.parameters,
            workgroups: [width.div_ceil(16), height.div_ceil(16), 1],
        })?;
        Ok(output)
    }
}
