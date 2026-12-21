//! Graph-native color selection for object segmentation.
use crate::{OBJECT_MARKER_THRESHOLD_FLOAT_WGSL, OBJECT_MARKER_THRESHOLD_UINT_WGSL};
use fluxen_core::{
    BufferDesc, BufferUsage, PixelFormat, ResourceDimension, TextureDesc, TextureUsage,
};
use fluxen_gpu::{
    Access, BufferBinding, BufferComputePass, BufferId, ComputePass, GraphError, MixedComputePass,
    RenderGraph, ShaderId, TextureId,
};
use fluxen_gpu::{GraphNode, RuntimeRepeatRegion};
const MAX_OBJECT_DISTANCE_STORAGE_BUFFER_BYTES: u64 = 128 * 1024 * 1024;
const MAX_LINEAR_WORKGROUPS_PER_DIMENSION: u32 = 65_535;

fn linear_workgroups_2d(item_count: u32, workgroup_size: u32) -> [u32; 3] {
    let total = item_count.div_ceil(workgroup_size).max(1);
    let x = total.min(MAX_LINEAR_WORKGROUPS_PER_DIMENSION);
    [x, total.div_ceil(x), 1]
}

pub(crate) fn object_components_tile_seam_pair_capacity(width: u32, height: u32) -> Option<u64> {
    const TILE_EXTENT: u64 = 16;

    if width == 0 || height == 0 {
        return None;
    }
    let pixel_count = u64::from(width).checked_mul(u64::from(height))?;
    if pixel_count > u64::from(u32::MAX - 1) {
        return None;
    }

    let width = u64::from(width);
    let height = u64::from(height);
    let tile_columns = width / TILE_EXTENT + u64::from(width % TILE_EXTENT != 0);
    let tile_rows = height / TILE_EXTENT + u64::from(height % TILE_EXTENT != 0);
    let vertical_boundaries = tile_columns - 1;
    let horizontal_boundaries = tile_rows - 1;

    let vertical_edges = height.checked_mul(vertical_boundaries)?;
    let horizontal_edges = width.checked_mul(horizontal_boundaries)?;
    let diagonal_edges = (vertical_boundaries
        .checked_mul(height.checked_sub(tile_rows)?)?
        .checked_add(horizontal_boundaries.checked_mul(width.checked_sub(1)?)?)?)
    .checked_mul(2)?;
    let capacity = vertical_edges
        .checked_add(horizontal_edges)?
        .checked_add(diagonal_edges)?;
    (capacity <= u64::from(u32::MAX)).then_some(capacity)
}

/// Selects the normalized color channel used to create an Object Marker foreground mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectMaskChannel {
    /// Rec. 709-like encoded luminance using fixed integer-compatible RGB weights.
    Luminance,
    /// The normalized red channel.
    Red,
}

/// Converts a declared 2D RGBA texture into the normalized RGBA8 mask domain used by Object Marker.
///
/// `Rgba8` is returned unchanged to preserve its existing threshold semantics. `Rgba16` channels
/// are interpreted as unsigned integers in `0..=65535`; float formats are interpreted as encoded
/// normalized values in `[0, 1]` (values outside that interval are clamped). The `threshold` keeps
/// the existing byte-scale `0..=255` meaning. Non-RGBA8 formats produce an opaque binary RGBA8
/// texture; the configured channel is evaluated before morphology and segmentation.
pub fn add_object_input_mask_to_graph(
    graph: &mut RenderGraph,
    input: TextureId,
    threshold: u8,
    channel: ObjectMaskChannel,
) -> Result<TextureId, ObjectThresholdError> {
    let desc = graph
        .texture_desc(input)
        .ok_or(GraphError::UnknownTexture { texture: input })?;
    if desc.dimension != ResourceDimension::D2 || desc.extent.width == 0 || desc.extent.height == 0
    {
        return Err(ObjectThresholdError::UnsupportedInput);
    }
    if desc.format == PixelFormat::Rgba8 {
        return Ok(input);
    }

    let shader_name = match desc.format {
        PixelFormat::Rgba16 => "motionforge.object_marker.threshold_uint",
        PixelFormat::Rgba16Float | PixelFormat::Rgba32Float => {
            "motionforge.object_marker.threshold_float"
        }
        PixelFormat::Rgba8 => unreachable!("RGBA8 returns above"),
        PixelFormat::R16Float | PixelFormat::R32Float => {
            return Err(ObjectThresholdError::UnsupportedInput);
        }
    };
    let shader_source = match desc.format {
        PixelFormat::Rgba16 => OBJECT_MARKER_THRESHOLD_UINT_WGSL,
        PixelFormat::Rgba16Float | PixelFormat::Rgba32Float => OBJECT_MARKER_THRESHOLD_FLOAT_WGSL,
        PixelFormat::Rgba8 => unreachable!("RGBA8 returns above"),
        PixelFormat::R16Float | PixelFormat::R32Float => {
            return Err(ObjectThresholdError::UnsupportedInput);
        }
    };
    let output = graph.create_texture(TextureDesc::rgba8_2d(
        desc.extent.width,
        desc.extent.height,
        TextureUsage::SAMPLED | TextureUsage::STORAGE,
    ))?;
    let shader = ShaderId::new(shader_name);
    graph.register_wgsl(shader.clone(), shader_source)?;
    let parameters = [
        desc.extent.width,
        desc.extent.height,
        u32::from(threshold),
        u32::from(channel == ObjectMaskChannel::Red),
    ]
    .into_iter()
    .flat_map(u32::to_ne_bytes)
    .collect();
    graph.add_compute_pass(ComputePass {
        label: "object marker normalized input threshold".into(),
        shader,
        reads: vec![input],
        writes: vec![output],
        workgroups: [
            desc.extent.width.div_ceil(16),
            desc.extent.height.div_ceil(16),
            1,
        ],
        parameters,
    })?;
    Ok(output)
}

/// Inclusive HSL selection ranges. Hue is in degrees; saturation and lightness are normalized.
/// A hue range whose start exceeds its end wraps around zero. Output is an opaque binary RGBA8 mask.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HslThreshold {
    hue: [f32; 2],
    saturation: [f32; 2],
    lightness: [f32; 2],
}

/// Maximum user-configured rounds accepted by fixed-budget helpers and initial chunks.
/// Runtime-convergent helpers derive their additional repeat limit from the image pixel count.
pub const MAX_OBJECT_GRAPH_ITERATIONS: u32 = 4096;

/// Invalid Object Marker parameters, unsupported extents, or graph resources.
#[derive(Debug)]
pub enum ObjectThresholdError {
    /// Ranges must be finite and within their domains; saturation and lightness must be ordered.
    InvalidRange,
    /// Iteration count must be positive and within the graph budget limit.
    InvalidIterationBudget {
        /// Requested iteration count.
        iterations: u32,
        /// Largest supported value.
        maximum: u32,
    },
    /// Contour edge slots exceed the sentinel-safe full-width GPU index representation.
    ContourIndexLimit {
        /// Input image pixel count.
        pixels: u32,
        /// Largest image pixel count supported by contour indexing.
        maximum_pixels: u32,
    },
    /// Input must be a supported two-dimensional texture.
    UnsupportedInput,
    /// Graph validation failed.
    Graph(GraphError),
}
impl std::fmt::Display for ObjectThresholdError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidRange => write!(f, "invalid threshold parameters"),
            Self::InvalidIterationBudget {
                iterations,
                maximum,
            } => write!(f, "iteration budget {iterations} must be in 1..={maximum}"),
            Self::ContourIndexLimit {
                pixels,
                maximum_pixels,
            } => write!(
                f,
                "contour extent has {pixels} pixels; sentinel-safe full-width edge identities support at most {maximum_pixels}"
            ),
            Self::UnsupportedInput => write!(f, "unsupported object segmentation input resources"),
            Self::Graph(e) => write!(f, "threshold graph: {e}"),
        }
    }
}
impl std::error::Error for ObjectThresholdError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Graph(error) => Some(error),
            _ => None,
        }
    }
}
impl From<GraphError> for ObjectThresholdError {
    fn from(e: GraphError) -> Self {
        Self::Graph(e)
    }
}
impl HslThreshold {
    /// Validates the inclusive ranges. Hue endpoints may be reversed to select across zero.
    pub fn new(
        hue: [f32; 2],
        saturation: [f32; 2],
        lightness: [f32; 2],
    ) -> Result<Self, ObjectThresholdError> {
        if hue
            .iter()
            .any(|v| !v.is_finite() || !(0.0..=360.0).contains(v))
            || [saturation, lightness].iter().any(|r| {
                r.iter().any(|v| !v.is_finite() || !(0.0..=1.0).contains(v)) || r[0] > r[1]
            })
        {
            return Err(ObjectThresholdError::InvalidRange);
        }
        Ok(Self {
            hue,
            saturation,
            lightness,
        })
    }
    /// Adds a 2D RGBA8 HSL threshold pass to the existing graph.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, ObjectThresholdError> {
        let desc = graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        if desc.dimension != ResourceDimension::D2 || desc.format != PixelFormat::Rgba8 {
            return Err(ObjectThresholdError::UnsupportedInput);
        }
        let output = graph.create_texture(TextureDesc {
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ..desc
        })?;
        let shader = ShaderId::new("motionforge.hsl_threshold");
        graph.register_wgsl(shader.clone(), include_str!("shaders/hsl_threshold.wgsl"))?;
        let mut parameters = Vec::with_capacity(32);
        for value in [desc.extent.width, desc.extent.height] {
            parameters.extend(value.to_ne_bytes());
        }
        for value in self
            .hue
            .into_iter()
            .chain(self.saturation)
            .chain(self.lightness)
        {
            parameters.extend(value.to_ne_bytes());
        }
        graph.add_compute_pass(ComputePass {
            label: "HSL threshold".into(),
            shader,
            reads: vec![input],
            writes: vec![output],
            workgroups: [
                desc.extent.width.div_ceil(16),
                desc.extent.height.div_ceil(16),
                1,
            ],
            parameters,
        })?;
        Ok(output)
    }
}

/// Inverted Gaussian adaptive selection of dark pixels in encoded RGBA8 images.
///
/// The square neighborhood has an odd side length of `2 * radius + 1`, clamp borders,
/// and sigma `0.3 * (radius - 1) + 0.8`. The luminance and weighted mean are computed
/// in floating point; this is not an exact OpenCV integer-rounding contract.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianAdaptiveThreshold {
    radius: u32,
    offset: f32,
}

impl GaussianAdaptiveThreshold {
    /// Creates a threshold with radius in 1..=15 and an offset in 8-bit luminance units.
    pub fn new(radius: u32, offset: f32) -> Result<Self, ObjectThresholdError> {
        if !(1..=15).contains(&radius) || !offset.is_finite() || !(-255.0..=255.0).contains(&offset)
        {
            return Err(ObjectThresholdError::InvalidRange);
        }
        Ok(Self { radius, offset })
    }
    /// Declares a clamped Gaussian adaptive pass in the supplied graph.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, ObjectThresholdError> {
        let desc = graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        if desc.dimension != ResourceDimension::D2 || desc.format != PixelFormat::Rgba8 {
            return Err(ObjectThresholdError::UnsupportedInput);
        }
        let output = graph.create_texture(TextureDesc {
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ..desc
        })?;
        let shader = ShaderId::new("motionforge.gaussian_adaptive_threshold");
        graph.register_wgsl(
            shader.clone(),
            include_str!("shaders/gaussian_adaptive_threshold.wgsl"),
        )?;
        let mut parameters = Vec::with_capacity(16);
        for value in [desc.extent.width, desc.extent.height, self.radius] {
            parameters.extend(value.to_ne_bytes());
        }
        parameters.extend(self.offset.to_ne_bytes());
        graph.add_compute_pass(ComputePass {
            label: "Gaussian adaptive threshold".into(),
            shader,
            reads: vec![input],
            writes: vec![output],
            workgroups: [
                desc.extent.width.div_ceil(16),
                desc.extent.height.div_ceil(16),
                1,
            ],
            parameters,
        })?;
        Ok(output)
    }
}

/// Declares an exact Euclidean distance transform for a binary RGBA8 mask.
///
/// Pixels with red channel below 0.5 are background. The returned RGBA32Float texture stores
/// distance in red, zero in green/blue and the input foreground mask in alpha. A mask with no
/// background yields positive infinity. The exact separable transform batches rows and columns so
/// its reusable scratch buffer fits WebGPU's guaranteed 128 MiB storage-buffer binding size. All
/// passes remain inside the graph and perform no host readback.
pub fn add_object_distance_to_graph(
    graph: &mut RenderGraph,
    input: TextureId,
) -> Result<TextureId, ObjectThresholdError> {
    let desc = graph
        .texture_desc(input)
        .ok_or(GraphError::UnknownTexture { texture: input })?;
    if desc.dimension != ResourceDimension::D2 || desc.format != PixelFormat::Rgba8 {
        return Err(ObjectThresholdError::UnsupportedInput);
    }
    if desc.extent.width == 0 || desc.extent.height == 0 {
        return Err(ObjectThresholdError::InvalidRange);
    }
    let pixel_count = u64::from(desc.extent.width) * u64::from(desc.extent.height);
    if pixel_count > u64::from(u32::MAX) {
        return Err(ObjectThresholdError::InvalidRange);
    }
    add_object_distance_linear_to_graph(graph, input, desc)
}

fn add_object_distance_linear_to_graph(
    graph: &mut RenderGraph,
    input: TextureId,
    desc: TextureDesc,
) -> Result<TextureId, ObjectThresholdError> {
    let width = desc.extent.width;
    let height = desc.extent.height;
    let storage_limit = MAX_OBJECT_DISTANCE_STORAGE_BUFFER_BYTES;
    let row_bytes_per_row = u64::from(width) * std::mem::size_of::<f32>() as u64;
    let column_bytes_per_column = u64::from(height) * 2 * std::mem::size_of::<f32>() as u64;
    let max_rows_per_batch = storage_limit / row_bytes_per_row;
    let max_columns_per_batch = storage_limit / column_bytes_per_column;
    if max_rows_per_batch == 0 || max_columns_per_batch == 0 {
        return Err(ObjectThresholdError::InvalidRange);
    }
    let row_batch_height = u64::from(height).min(max_rows_per_batch) as u32;
    let column_batch_width = u64::from(width).min(max_columns_per_batch) as u32;
    let row_scratch_bytes = row_bytes_per_row * u64::from(row_batch_height);
    let column_scratch_bytes = column_bytes_per_column * u64::from(column_batch_width);
    let scratch = graph.create_buffer(BufferDesc::new(
        row_scratch_bytes.max(column_scratch_bytes),
        BufferUsage::STORAGE,
    ))?;
    let intermediate = graph.create_texture(TextureDesc::rgba32_float_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::STORAGE,
    ))?;
    let output = graph.create_texture(TextureDesc::rgba32_float_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
    ))?;
    let rows_shader = ShaderId::new("motionforge.object_distance_linear_rows");
    graph.register_wgsl(
        rows_shader.clone(),
        include_str!("shaders/object_distance_linear_rows.wgsl"),
    )?;
    let mut row_start = 0;
    while row_start < height {
        let rows = row_batch_height.min(height - row_start);
        let parameters = [width, height, row_start, rows]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        graph.add_mixed_compute_pass(MixedComputePass {
            label: format!(
                "object distance separable horizontal rows {row_start}..{}",
                row_start + rows
            ),
            shader: rows_shader.clone(),
            reads: vec![input],
            writes: vec![intermediate],
            buffer_bindings: vec![BufferBinding::storage(2, scratch, Access::ReadWrite)],
            buffer_reads: vec![scratch],
            buffer_writes: vec![scratch],
            workgroups: [1, rows, 1],
            parameters,
        })?;
        row_start += rows;
    }
    let columns_shader = ShaderId::new("motionforge.object_distance_linear_columns");
    graph.register_wgsl(
        columns_shader.clone(),
        include_str!("shaders/object_distance_linear_columns.wgsl"),
    )?;
    let mut column_start = 0;
    while column_start < width {
        let columns = column_batch_width.min(width - column_start);
        let parameters = [width, height, column_start, columns]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        graph.add_mixed_compute_pass(MixedComputePass {
            label: format!(
                "object distance separable vertical columns {column_start}..{}",
                column_start + columns
            ),
            shader: columns_shader.clone(),
            reads: vec![intermediate],
            writes: vec![output],
            buffer_bindings: vec![BufferBinding::storage(2, scratch, Access::ReadWrite)],
            buffer_reads: vec![scratch],
            buffer_writes: vec![scratch],
            workgroups: [columns.div_ceil(8), 1, 1],
            parameters,
        })?;
        column_start += columns;
    }
    Ok(output)
}

/// Declares Gaussian smoothing and local-maximum detection for an object distance image.
///
/// `distance` must be the RGBA32Float output of the distance graph pass. The 1–250 pixel radius defines a rounded elliptical
/// neighborhood. Values below 0.5 and points outside the foreground are discarded. Comparisons
/// within 1e-6 relative tolerance count as ties, absorbing small device `sqrt` rounding
/// differences in the upstream distance transform. The result is an opaque RGBA8 peak mask; it
/// is not yet a component-labelled marker image. A small
/// component can lose all peaks to a larger neighbor and requires a later component fallback.
pub fn add_object_peaks_to_graph(
    graph: &mut RenderGraph,
    distance: TextureId,
    radius: u32,
) -> Result<TextureId, ObjectThresholdError> {
    if !(1..=250).contains(&radius) {
        return Err(ObjectThresholdError::InvalidRange);
    }
    validate_object_distance_texture(graph, distance)?;
    let blurred = crate::GaussianBlur::new(4, 1.0)
        .expect("fixed Gaussian is valid")
        .add_to_graph(graph, distance)?;
    add_object_peaks_from_blurred_distance_to_graph(graph, distance, blurred, radius)
}

/// Declares object peak extraction using an already blurred distance texture.
///
/// This is an implementation hook for compound library nodes that share the same blur with
/// another graph operation. The original distance texture is still read for foreground masking.
pub fn add_object_peaks_from_blurred_distance_to_graph(
    graph: &mut RenderGraph,
    distance: TextureId,
    blurred_distance: TextureId,
    radius: u32,
) -> Result<TextureId, ObjectThresholdError> {
    if !(1..=250).contains(&radius) {
        return Err(ObjectThresholdError::InvalidRange);
    }
    let distance_desc = validate_object_distance_texture(graph, distance)?;
    let blurred_desc = graph
        .texture_desc(blurred_distance)
        .ok_or(GraphError::UnknownTexture {
            texture: blurred_distance,
        })?;
    if blurred_desc.dimension != distance_desc.dimension
        || blurred_desc.format != distance_desc.format
        || blurred_desc.extent != distance_desc.extent
    {
        return Err(ObjectThresholdError::UnsupportedInput);
    }
    let output = graph.create_texture(TextureDesc::rgba8_2d(
        distance_desc.extent.width,
        distance_desc.extent.height,
        TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
    ))?;
    let shader = ShaderId::new("motionforge.object_distance_peaks");
    graph.register_wgsl(
        shader.clone(),
        include_str!("shaders/object_distance_peaks.wgsl"),
    )?;
    let mut parameters = vec![0u8; 16];
    parameters[..4].copy_from_slice(&radius.to_ne_bytes());
    graph.add_compute_pass(ComputePass {
        label: "object distance peaks".into(),
        shader,
        reads: vec![blurred_distance, distance],
        writes: vec![output],
        workgroups: [
            distance_desc.extent.width.div_ceil(16),
            distance_desc.extent.height.div_ceil(16),
            1,
        ],
        parameters,
    })?;
    Ok(output)
}

fn validate_object_distance_texture(
    graph: &RenderGraph,
    distance: TextureId,
) -> Result<TextureDesc, ObjectThresholdError> {
    let desc = graph
        .texture_desc(distance)
        .ok_or(GraphError::UnknownTexture { texture: distance })?;
    if desc.dimension != ResourceDimension::D2 || desc.format != PixelFormat::Rgba32Float {
        return Err(ObjectThresholdError::UnsupportedInput);
    }
    Ok(desc)
}

/// Declares bounded eight-connected component labeling of an RGBA8 binary mask on the GPU.
///
/// `iterations` is a positive fixed graph budget. The returned buffer contains one `u32` label
/// per pixel followed by one status word: zero means the last two iterations matched; one means
/// further iterations are required. A zero label is background. Foreground labels are the
/// one-based index of the first pixel in the component once converged. The caller must check the
/// status before consuming the labels; no host round-trip occurs between graph passes.
pub fn add_object_components_to_graph(
    graph: &mut RenderGraph,
    mask: TextureId,
    iterations: u32,
) -> Result<fluxen_gpu::BufferId, ObjectThresholdError> {
    add_object_components_with_connectivity(graph, mask, iterations, 8, false, false)
}

/// Declares synchronous eight-connected component labeling with executor-driven convergence.
///
/// `initial_iterations` controls the first static chunk. The graph contains one bounded repeat
/// chunk and a checked status word; a session repeats it until the canonical labels stop changing
/// or the conservative pixel-count-derived limit is exhausted. The largest possible simple path
/// through `P` foreground pixels has `P - 1` edges, and one unchanged round observes its fixed
/// point, so `P` propagation rounds are sufficient. This helper preserves the synchronous
/// recurrence and does not eagerly expand that bound into the render plan.
pub fn add_object_components_until_converged_to_graph(
    graph: &mut RenderGraph,
    mask: TextureId,
    initial_iterations: u32,
) -> Result<fluxen_gpu::BufferId, ObjectThresholdError> {
    add_object_components_with_connectivity(graph, mask, initial_iterations, 8, false, true)
}

/// Declares bounded pointer-jump labeling of eight-connected components on the GPU.
///
/// The result uses the same canonical one-based row-major labels and appended status word as
/// [`add_object_components_to_graph`]. Each round propagates direct-neighbor minima and jumps
/// through the current parent labels. Status is zero only when the final round made no changes;
/// nonzero status means the configured budget was insufficient and the labels are incomplete.
/// Intermediate labels intentionally differ from the synchronous recurrence in
/// [`add_object_components_to_graph`]. No host round-trip occurs between graph passes.
pub fn add_object_components_pointer_jump_to_graph(
    graph: &mut RenderGraph,
    mask: TextureId,
    max_rounds: u32,
) -> Result<fluxen_gpu::BufferId, ObjectThresholdError> {
    add_object_components_with_connectivity(graph, mask, max_rounds, 8, true, false)
}

/// Declares pointer-jump component labeling with executor-driven convergence.
///
/// `initial_rounds` controls the first static chunk. The graph registers a dedicated status-gated
/// repeat region and uses a checked pixel-count bound: direct-neighbor minima in each pointer-jump
/// update guarantee that the component minimum advances at least one graph edge per round, and one
/// unchanged round confirms convergence. The configured recurrence may converge faster, but no
/// logarithmic worst-case performance is promised. Downstream graph stages run only after this
/// component stage reports status zero.
pub fn add_object_components_pointer_jump_until_converged_to_graph(
    graph: &mut RenderGraph,
    mask: TextureId,
    initial_rounds: u32,
) -> Result<fluxen_gpu::BufferId, ObjectThresholdError> {
    add_object_components_with_connectivity(graph, mask, initial_rounds, 8, true, true)
}

/// Graph resources declared by resident tiled 8-connected component labeling.
///
/// These full-frame buffers use checked `O(P)` sizing. Execution and readback remain owned by
/// `GraphSession`; this descriptor does not submit backend work.
#[derive(Debug)]
pub enum ObjectComponentsTiledError {
    /// Pixel or graph-buffer payload exceeds the solver's checked representational limits.
    CapacityOverflow,
    /// The input is not a nonempty two-dimensional RGBA8 mask.
    UnsupportedInput,
    /// Graph resource or pass declaration failed.
    Graph(GraphError),
}

impl std::fmt::Display for ObjectComponentsTiledError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CapacityOverflow => write!(f, "tiled component resources exceed checked limits"),
            Self::UnsupportedInput => {
                write!(f, "resident tiled CCL requires a nonempty 2D RGBA8 mask")
            }
            Self::Graph(error) => write!(f, "resident tiled component graph: {error}"),
        }
    }
}

impl std::error::Error for ObjectComponentsTiledError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Graph(error) => Some(error),
            _ => None,
        }
    }
}

impl From<GraphError> for ObjectComponentsTiledError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
}

/// Resident graph resources for tiled 8-connected component labeling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectComponentsTiled {
    /// Minimum global row-major representative for each pixel after tile-local convergence.
    pub local_labels: BufferId,
    /// Runtime condition for local-tile convergence (`0` stable, `1` repeat, `>1` failure).
    pub local_status: BufferId,
    /// Per-tile local convergence/validation flags and later per-group merge flags.
    pub tile_flags: BufferId,
    /// Atomic header followed by the bounded cross-tile pixel-adjacency pair list.
    pub seam_pairs_and_count: BufferId,
    /// First ping-pong table for global component roots.
    pub root_a: BufferId,
    /// Second ping-pong table for global component roots.
    pub root_b: BufferId,
    /// Runtime condition for seam-root convergence (`0` stable, `1` repeat, `>1` failure).
    pub merge_status: BufferId,
    /// Canonical per-pixel labels followed by the final zero status word.
    pub labels_and_status: BufferId,
    /// Input extent shared by tiled outputs.
    pub extent: fluxen_core::Extent,
    /// Maximum number of cross-tile 8-neighbor pixel adjacencies.
    pub max_seam_pair_count: u64,
}

/// Declares resident tiled 8-connected component labeling in the caller-owned graph.
///
/// The implementation uses fixed 16×16 tiles and full-frame `O(P)` buffers. Resource arithmetic
/// is checked before graph mutation; unsupported capacities return a typed error. The graph
/// remains caller-owned and no GPU work is submitted.
pub fn add_object_components_tiled_to_graph(
    graph: &mut RenderGraph,
    mask: TextureId,
) -> Result<ObjectComponentsTiled, ObjectComponentsTiledError> {
    graph.attach(ObjectComponentsTiledNode { mask })
}

struct ObjectComponentsTiledNode {
    mask: TextureId,
}

fn register_tiled_component_shaders(graph: &mut RenderGraph) -> Result<(), GraphError> {
    for (name, source) in [
        (
            "local_init",
            include_str!("shaders/object_components_tiled_local_init.wgsl"),
        ),
        (
            "local_propagate",
            include_str!("shaders/object_components_tiled_local_propagate.wgsl"),
        ),
        (
            "local_check",
            include_str!("shaders/object_components_tiled_local_check.wgsl"),
        ),
        (
            "local_reduce",
            include_str!("shaders/object_components_tiled_local_reduce.wgsl"),
        ),
        (
            "seam_header_init",
            include_str!("shaders/object_components_tiled_seam_header_init.wgsl"),
        ),
        (
            "seam_pairs",
            include_str!("shaders/object_components_tiled_seam_pairs.wgsl"),
        ),
        (
            "roots_init",
            include_str!("shaders/object_components_tiled_roots_init.wgsl"),
        ),
        (
            "roots_copy",
            include_str!("shaders/object_components_tiled_roots_copy.wgsl"),
        ),
        (
            "roots_merge",
            include_str!("shaders/object_components_tiled_roots_merge.wgsl"),
        ),
        (
            "merge_check",
            include_str!("shaders/object_components_tiled_merge_check.wgsl"),
        ),
        (
            "merge_reduce",
            include_str!("shaders/object_components_tiled_merge_reduce.wgsl"),
        ),
        (
            "flatten",
            include_str!("shaders/object_components_tiled_flatten.wgsl"),
        ),
    ] {
        graph.register_wgsl(
            ShaderId::new(format!("motionforge.object_components_tiled_{name}")),
            source,
        )?;
    }
    Ok(())
}

impl GraphNode for ObjectComponentsTiledNode {
    type Output = ObjectComponentsTiled;
    type Error = ObjectComponentsTiledError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        use fluxen_core::{BufferDesc, BufferUsage};

        const TILE: u32 = 16;
        const LOCAL_ROUNDS_PER_PASS: u32 = 30;
        const LOCAL_ROUNDS_PER_CHUNK: u32 = LOCAL_ROUNDS_PER_PASS * 2;
        const ROOT_ROUNDS_PER_CHUNK: u32 = 2;
        const MAX_WORKGROUPS_PER_DIMENSION: u64 = 65_535;

        let desc = graph
            .texture_desc(self.mask)
            .ok_or(GraphError::UnknownTexture { texture: self.mask })?;
        if desc.dimension != ResourceDimension::D2
            || desc.format != PixelFormat::Rgba8
            || desc.extent.width == 0
            || desc.extent.height == 0
        {
            return Err(ObjectComponentsTiledError::UnsupportedInput);
        }

        let width = desc.extent.width;
        let height = desc.extent.height;
        let pixels = u64::from(width)
            .checked_mul(u64::from(height))
            .filter(|pixels| *pixels <= u64::from(u32::MAX - 1))
            .ok_or(ObjectComponentsTiledError::CapacityOverflow)?;
        let tile_columns = width.div_ceil(TILE);
        let tile_rows = height.div_ceil(TILE);
        let tile_count = u64::from(tile_columns)
            .checked_mul(u64::from(tile_rows))
            .ok_or(ObjectComponentsTiledError::CapacityOverflow)?;
        let max_seam_pair_count = object_components_tile_seam_pair_capacity(width, height)
            .ok_or(ObjectComponentsTiledError::CapacityOverflow)?;
        let max_seam_pair_count_u32 = u32::try_from(max_seam_pair_count)
            .map_err(|_| ObjectComponentsTiledError::CapacityOverflow)?;
        let local_label_bytes = pixels
            .checked_mul(4)
            .ok_or(ObjectComponentsTiledError::CapacityOverflow)?;
        let tile_flag_bytes = tile_count
            .checked_mul(4)
            .ok_or(ObjectComponentsTiledError::CapacityOverflow)?;
        let pair_bytes = max_seam_pair_count
            .checked_mul(8)
            .and_then(|bytes| bytes.checked_add(8))
            .ok_or(ObjectComponentsTiledError::CapacityOverflow)?;
        let root_bytes = local_label_bytes;
        let output_bytes = pixels
            .checked_add(1)
            .and_then(|count| count.checked_mul(4))
            .ok_or(ObjectComponentsTiledError::CapacityOverflow)?;
        for buffer_bytes in [local_label_bytes, tile_flag_bytes, pair_bytes, output_bytes] {
            u32::try_from(buffer_bytes)
                .map_err(|_| ObjectComponentsTiledError::CapacityOverflow)?;
        }
        let root_group_count = pixels.div_ceil(256);
        let merge_dispatch_count = pixels.max(max_seam_pair_count).div_ceil(256);
        let split_dispatch = |group_count: u64| {
            let groups_x = group_count.clamp(1, MAX_WORKGROUPS_PER_DIMENSION);
            let groups_y = group_count.div_ceil(groups_x);
            if groups_y > MAX_WORKGROUPS_PER_DIMENSION {
                return Err(ObjectComponentsTiledError::CapacityOverflow);
            }
            Ok([
                u32::try_from(groups_x)
                    .map_err(|_| ObjectComponentsTiledError::CapacityOverflow)?,
                u32::try_from(groups_y)
                    .map_err(|_| ObjectComponentsTiledError::CapacityOverflow)?,
                1,
            ])
        };
        let root_workgroups = split_dispatch(root_group_count)?;
        let merge_workgroups = split_dispatch(merge_dispatch_count)?;
        let root_maximum_repeats = pixels
            .div_ceil(u64::from(ROOT_ROUNDS_PER_CHUNK))
            .saturating_sub(1)
            .max(1);

        let usage = BufferUsage::STORAGE | BufferUsage::COPY_SRC;
        let local_labels = graph.create_buffer(BufferDesc::new(local_label_bytes, usage))?;
        let local_status = graph.create_buffer(BufferDesc::new(4, usage))?;
        let tile_flags = graph.create_buffer(BufferDesc::new(tile_flag_bytes, usage))?;
        let seam_pairs_and_count = graph.create_buffer(BufferDesc::new(pair_bytes, usage))?;
        let root_a = graph.create_buffer(BufferDesc::new(root_bytes, usage))?;
        let root_b = graph.create_buffer(BufferDesc::new(root_bytes, usage))?;
        let merge_status = graph.create_buffer(BufferDesc::new(4, usage))?;
        let labels_and_status = graph.create_buffer(BufferDesc::new(output_bytes, usage))?;

        let parameters = [
            width,
            height,
            tile_columns,
            tile_rows,
            max_seam_pair_count_u32,
        ]
        .into_iter()
        .flat_map(u32::to_ne_bytes)
        .collect::<Vec<_>>();
        register_tiled_component_shaders(graph)?;

        let tile_workgroups = [width.div_ceil(TILE), height.div_ceil(TILE), 1];
        let with_linear_groups_x = |groups_x: u32| {
            parameters
                .iter()
                .copied()
                .chain(groups_x.to_ne_bytes())
                .collect::<Vec<_>>()
        };
        let root_init_parameters = with_linear_groups_x(root_workgroups[0]);
        let root_check_parameters = root_init_parameters.clone();
        let merge_parameters = with_linear_groups_x(merge_workgroups[0]);
        let root_check_workgroups = root_workgroups;

        let local_init = ShaderId::new("motionforge.object_components_tiled_local_init");
        graph.add_mixed_compute_pass(MixedComputePass {
            label: "initialize tiled component labels".into(),
            shader: local_init,
            reads: vec![self.mask],
            writes: vec![],
            buffer_bindings: vec![
                BufferBinding::storage(1, local_labels, Access::Write),
                BufferBinding::storage(2, tile_flags, Access::Write),
            ],
            buffer_reads: vec![],
            buffer_writes: vec![local_labels, tile_flags],
            workgroups: tile_workgroups,
            parameters: parameters.clone(),
        })?;

        let local_propagate = ShaderId::new("motionforge.object_components_tiled_local_propagate");
        let local_check = ShaderId::new("motionforge.object_components_tiled_local_check");
        let local_reduce = ShaderId::new("motionforge.object_components_tiled_local_reduce");
        let add_local_propagation = |graph: &mut RenderGraph, label: String| {
            graph.add_mixed_compute_pass(MixedComputePass {
                label,
                shader: local_propagate.clone(),
                reads: vec![],
                writes: vec![],
                buffer_bindings: vec![
                    BufferBinding::storage(0, local_labels, Access::ReadWrite),
                    BufferBinding::storage(1, tile_flags, Access::ReadWrite),
                ],
                buffer_reads: vec![local_labels, tile_flags],
                buffer_writes: vec![local_labels, tile_flags],
                workgroups: tile_workgroups,
                parameters: parameters.clone(),
            })
        };
        let add_local_check = |graph: &mut RenderGraph, label: String| {
            graph.add_mixed_compute_pass(MixedComputePass {
                label,
                shader: local_check.clone(),
                reads: vec![self.mask],
                writes: vec![],
                buffer_bindings: vec![
                    BufferBinding::storage(1, local_labels, Access::Read),
                    BufferBinding::storage(2, tile_flags, Access::ReadWrite),
                ],
                buffer_reads: vec![local_labels, tile_flags],
                buffer_writes: vec![tile_flags],
                workgroups: tile_workgroups,
                parameters: parameters.clone(),
            })
        };
        let add_local_reduce = |graph: &mut RenderGraph, label: String| {
            graph.add_mixed_compute_pass(MixedComputePass {
                label,
                shader: local_reduce.clone(),
                reads: vec![],
                writes: vec![],
                buffer_bindings: vec![
                    BufferBinding::storage(0, tile_flags, Access::Read),
                    BufferBinding::storage(1, local_status, Access::Write),
                ],
                buffer_reads: vec![tile_flags],
                buffer_writes: vec![local_status],
                workgroups: [1, 1, 1],
                parameters: parameters.clone(),
            })
        };

        add_local_propagation(graph, "tiled component local round block 0".into())?;
        add_local_propagation(graph, "tiled component local round block 1".into())?;
        let initial_local_check = add_local_check(graph, "check tiled component labels".into())?;
        let initial_local_reduce =
            add_local_reduce(graph, "reduce tiled component local status".into())?;

        let repeat_local_a =
            add_local_propagation(graph, "repeat tiled component local block 0".into())?;
        let repeat_local_b =
            add_local_propagation(graph, "repeat tiled component local block 1".into())?;
        let repeat_local_check =
            add_local_check(graph, "check repeated tiled component labels".into())?;
        let repeat_local_reduce =
            add_local_reduce(graph, "reduce repeated tiled component local status".into())?;
        graph.register_runtime_repeat_region(RuntimeRepeatRegion {
            initial_passes: vec![initial_local_check, initial_local_reduce],
            passes: vec![
                repeat_local_a,
                repeat_local_b,
                repeat_local_check,
                repeat_local_reduce,
            ],
            condition_buffer: local_status,
            condition_offset: 0,
            rounds_per_chunk: LOCAL_ROUNDS_PER_CHUNK,
            chunks_per_submission: 1,
            maximum_repeats: 4,
        })?;

        let seam_header_init =
            ShaderId::new("motionforge.object_components_tiled_seam_header_init");
        graph.add_mixed_compute_pass(MixedComputePass {
            label: "initialize tiled component seam list".into(),
            shader: seam_header_init,
            reads: vec![],
            writes: vec![],
            buffer_bindings: vec![BufferBinding::storage(
                0,
                seam_pairs_and_count,
                Access::Write,
            )],
            buffer_reads: vec![],
            buffer_writes: vec![seam_pairs_and_count],
            workgroups: [1, 1, 1],
            parameters: parameters.clone(),
        })?;

        let seam_pairs = ShaderId::new("motionforge.object_components_tiled_seam_pairs");
        graph.add_mixed_compute_pass(MixedComputePass {
            label: "emit tiled component seam adjacencies".into(),
            shader: seam_pairs,
            reads: vec![],
            writes: vec![],
            buffer_bindings: vec![
                BufferBinding::storage(0, local_labels, Access::Read),
                BufferBinding::storage(1, seam_pairs_and_count, Access::ReadWrite),
            ],
            buffer_reads: vec![local_labels, seam_pairs_and_count],
            buffer_writes: vec![seam_pairs_and_count],
            workgroups: tile_workgroups,
            parameters: parameters.clone(),
        })?;

        let root_init = ShaderId::new("motionforge.object_components_tiled_roots_init");
        graph.add_mixed_compute_pass(MixedComputePass {
            label: "initialize tiled component roots".into(),
            shader: root_init,
            reads: vec![],
            writes: vec![],
            buffer_bindings: vec![
                BufferBinding::storage(0, root_a, Access::Write),
                BufferBinding::storage(1, root_b, Access::Write),
            ],
            buffer_reads: vec![],
            buffer_writes: vec![root_a, root_b],
            workgroups: root_workgroups,
            parameters: root_init_parameters,
        })?;

        let root_copy = ShaderId::new("motionforge.object_components_tiled_roots_copy");
        let root_merge = ShaderId::new("motionforge.object_components_tiled_roots_merge");
        let add_root_round =
            |graph: &mut RenderGraph,
             current: BufferId,
             next: BufferId,
             round_index: u32|
             -> Result<[fluxen_gpu::PassId; 2], ObjectComponentsTiledError> {
                let copy = graph.add_mixed_compute_pass(MixedComputePass {
                    label: format!("copy tiled component roots for round {round_index}"),
                    shader: root_copy.clone(),
                    reads: vec![],
                    writes: vec![],
                    buffer_bindings: vec![
                        BufferBinding::storage(0, current, Access::Read),
                        BufferBinding::storage(1, next, Access::Write),
                    ],
                    buffer_reads: vec![current],
                    buffer_writes: vec![next],
                    workgroups: merge_workgroups,
                    parameters: merge_parameters.clone(),
                })?;
                let merge = graph.add_mixed_compute_pass(MixedComputePass {
                    label: format!("merge tiled component roots for round {round_index}"),
                    shader: root_merge.clone(),
                    reads: vec![],
                    writes: vec![],
                    buffer_bindings: vec![
                        BufferBinding::storage(0, current, Access::Read),
                        BufferBinding::storage(1, seam_pairs_and_count, Access::Read),
                        BufferBinding::storage(2, next, Access::ReadWrite),
                    ],
                    buffer_reads: vec![current, seam_pairs_and_count, next],
                    buffer_writes: vec![next],
                    workgroups: merge_workgroups,
                    parameters: merge_parameters.clone(),
                })?;
                Ok([copy, merge])
            };

        add_root_round(graph, root_a, root_b, 0)?;
        add_root_round(graph, root_b, root_a, 1)?;

        let merge_check = ShaderId::new("motionforge.object_components_tiled_merge_check");
        let add_merge_check = |graph: &mut RenderGraph, label: String| {
            graph.add_mixed_compute_pass(MixedComputePass {
                label,
                shader: merge_check.clone(),
                reads: vec![],
                writes: vec![],
                buffer_bindings: vec![
                    BufferBinding::storage(0, root_a, Access::Read),
                    BufferBinding::storage(1, root_b, Access::Read),
                    BufferBinding::storage(2, seam_pairs_and_count, Access::Read),
                    BufferBinding::storage(3, tile_flags, Access::Write),
                ],
                buffer_reads: vec![root_a, root_b, seam_pairs_and_count],
                buffer_writes: vec![tile_flags],
                workgroups: root_check_workgroups,
                parameters: root_check_parameters.clone(),
            })
        };
        let merge_reduce = ShaderId::new("motionforge.object_components_tiled_merge_reduce");
        let add_merge_reduce = |graph: &mut RenderGraph, label: String| {
            graph.add_mixed_compute_pass(MixedComputePass {
                label,
                shader: merge_reduce.clone(),
                reads: vec![],
                writes: vec![],
                buffer_bindings: vec![
                    BufferBinding::storage(0, tile_flags, Access::Read),
                    BufferBinding::storage(1, merge_status, Access::Write),
                ],
                buffer_reads: vec![tile_flags],
                buffer_writes: vec![merge_status],
                workgroups: [1, 1, 1],
                parameters: parameters.clone(),
            })
        };
        let initial_merge_check =
            add_merge_check(graph, "check tiled component root changes".into())?;
        let initial_merge_reduce =
            add_merge_reduce(graph, "reduce tiled component root status".into())?;

        let mut repeat_root_passes = Vec::with_capacity(6);
        repeat_root_passes.extend(add_root_round(graph, root_a, root_b, 2)?);
        repeat_root_passes.extend(add_root_round(graph, root_b, root_a, 3)?);
        repeat_root_passes.push(add_merge_check(
            graph,
            "check repeated tiled component roots".into(),
        )?);
        repeat_root_passes.push(add_merge_reduce(
            graph,
            "reduce repeated tiled component root status".into(),
        )?);
        graph.register_runtime_repeat_region(RuntimeRepeatRegion {
            initial_passes: vec![initial_merge_check, initial_merge_reduce],
            passes: repeat_root_passes,
            condition_buffer: merge_status,
            condition_offset: 0,
            rounds_per_chunk: ROOT_ROUNDS_PER_CHUNK,
            chunks_per_submission: 1,
            maximum_repeats: root_maximum_repeats,
        })?;

        let flatten = ShaderId::new("motionforge.object_components_tiled_flatten");
        graph.add_mixed_compute_pass(MixedComputePass {
            label: "flatten tiled component roots to canonical labels".into(),
            shader: flatten,
            reads: vec![],
            writes: vec![],
            buffer_bindings: vec![
                BufferBinding::storage(0, local_labels, Access::Read),
                BufferBinding::storage(1, root_a, Access::Read),
                BufferBinding::storage(2, local_status, Access::Read),
                BufferBinding::storage(3, merge_status, Access::Read),
                BufferBinding::storage(4, labels_and_status, Access::Write),
            ],
            buffer_reads: vec![local_labels, root_a, local_status, merge_status],
            buffer_writes: vec![labels_and_status],
            workgroups: tile_workgroups,
            parameters: parameters.clone(),
        })?;

        Ok(ObjectComponentsTiled {
            local_labels,
            local_status,
            tile_flags,
            seam_pairs_and_count,
            root_a,
            root_b,
            merge_status,
            labels_and_status,
            extent: desc.extent,
            max_seam_pair_count,
        })
    }
}

fn add_object_components_with_connectivity(
    graph: &mut RenderGraph,
    mask: TextureId,
    iterations: u32,
    connectivity: u32,
    pointer_jump: bool,
    runtime_convergence: bool,
) -> Result<fluxen_gpu::BufferId, ObjectThresholdError> {
    use fluxen_core::{BufferDesc, BufferUsage};
    use fluxen_gpu::{Access, BufferBinding, BufferComputePass, MixedComputePass};
    if !(1..=MAX_OBJECT_GRAPH_ITERATIONS).contains(&iterations) {
        return Err(ObjectThresholdError::InvalidIterationBudget {
            iterations,
            maximum: MAX_OBJECT_GRAPH_ITERATIONS,
        });
    }
    let desc = graph
        .texture_desc(mask)
        .ok_or(GraphError::UnknownTexture { texture: mask })?;
    if desc.dimension != ResourceDimension::D2 || desc.format != PixelFormat::Rgba8 {
        return Err(ObjectThresholdError::UnsupportedInput);
    }
    let count = desc
        .extent
        .width
        .checked_mul(desc.extent.height)
        .and_then(|n| n.checked_add(1))
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let bytes = u64::from(count - 1) * 4;
    let usage = BufferUsage::STORAGE | BufferUsage::COPY_SRC;
    let mut previous = graph.create_buffer(BufferDesc::new(bytes, usage))?;
    let mut next = graph.create_buffer(BufferDesc::new(bytes, usage))?;
    let dimensions = graph.create_buffer(BufferDesc::new(
        12,
        BufferUsage::STORAGE | BufferUsage::COPY_DST,
    ))?;
    graph.add_buffer_upload(
        dimensions,
        [desc.extent.width, desc.extent.height, connectivity]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect(),
    )?;
    let initialize = ShaderId::new("motionforge.object_components_init");
    graph.register_wgsl(
        initialize.clone(),
        include_str!("shaders/object_components_init.wgsl"),
    )?;
    let groups = [
        desc.extent.width.div_ceil(16),
        desc.extent.height.div_ceil(16),
        1,
    ];
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "initialize object components".into(),
        shader: initialize,
        reads: vec![mask],
        writes: vec![],
        buffer_bindings: vec![BufferBinding::storage(1, previous, Access::Write)],
        buffer_reads: vec![],
        buffer_writes: vec![previous],
        workgroups: groups,
        parameters: vec![0; 16],
    })?;
    let propagate = if pointer_jump {
        ShaderId::new("motionforge.object_components_pointer_jump")
    } else {
        ShaderId::new("motionforge.object_components_propagate")
    };
    graph.register_wgsl(
        propagate.clone(),
        if pointer_jump {
            include_str!("shaders/object_components_pointer_jump.wgsl")
        } else {
            include_str!("shaders/object_components_propagate.wgsl")
        },
    )?;
    for iteration in 0..iterations {
        graph.add_buffer_compute_pass(BufferComputePass {
            label: format!("object components iteration {iteration}"),
            shader: propagate.clone(),
            reads: vec![previous, dimensions],
            writes: vec![next],
            bindings: vec![
                BufferBinding::storage(0, previous, Access::Read),
                BufferBinding::storage(1, next, Access::Write),
                BufferBinding::storage(2, dimensions, Access::Read),
            ],
            workgroups: groups,
            parameters: vec![],
        })?;
        std::mem::swap(&mut previous, &mut next);
    }
    let output = graph.create_buffer(BufferDesc::new(u64::from(count) * 4, usage))?;
    let group_count = u64::from(groups[0]) * u64::from(groups[1]);
    let check_flags =
        graph.create_buffer(BufferDesc::new(group_count * 4, BufferUsage::STORAGE))?;
    let check = ShaderId::new("motionforge.object_components_check");
    graph.register_wgsl(
        check.clone(),
        include_str!("shaders/object_components_check.wgsl"),
    )?;
    let initial_check = graph.add_buffer_compute_pass(BufferComputePass {
        label: "check object component convergence".into(),
        shader: check.clone(),
        reads: vec![previous, next, dimensions],
        writes: vec![output, check_flags],
        bindings: vec![
            BufferBinding::storage(0, previous, Access::Read),
            BufferBinding::storage(1, next, Access::Read),
            BufferBinding::storage(2, output, Access::Write),
            BufferBinding::storage(3, dimensions, Access::Read),
            BufferBinding::storage(4, check_flags, Access::Write),
        ],
        workgroups: groups,
        parameters: vec![],
    })?;
    let reduce = ShaderId::new("motionforge.object_components_check_reduce");
    graph.register_wgsl(
        reduce.clone(),
        include_str!("shaders/object_components_check_reduce.wgsl"),
    )?;
    let initial_reduce = graph.add_buffer_compute_pass(BufferComputePass {
        label: "reduce object component convergence flags".into(),
        shader: reduce.clone(),
        reads: vec![check_flags],
        writes: vec![output],
        bindings: vec![
            BufferBinding::storage(0, check_flags, Access::Read),
            BufferBinding::storage(1, output, Access::Write),
        ],
        workgroups: [1, 1, 1],
        parameters: vec![],
    })?;
    if runtime_convergence {
        let chunk_rounds = iterations.clamp(64, 256);
        let rounds_per_chunk = chunk_rounds + (chunk_rounds % 2);
        let mut repeat_passes = Vec::with_capacity(rounds_per_chunk as usize + 2);
        for iteration in 0..rounds_per_chunk {
            repeat_passes.push(graph.add_buffer_compute_pass(BufferComputePass {
                label: format!("object components convergence iteration {iteration}"),
                shader: propagate.clone(),
                reads: vec![previous, dimensions],
                writes: vec![next],
                bindings: vec![
                    BufferBinding::storage(0, previous, Access::Read),
                    BufferBinding::storage(1, next, Access::Write),
                    BufferBinding::storage(2, dimensions, Access::Read),
                ],
                workgroups: groups,
                parameters: vec![],
            })?);
            std::mem::swap(&mut previous, &mut next);
        }
        let repeat_check = graph.add_buffer_compute_pass(BufferComputePass {
            label: "check repeated object component convergence".into(),
            shader: check.clone(),
            reads: vec![previous, next, dimensions],
            writes: vec![output, check_flags],
            bindings: vec![
                BufferBinding::storage(0, previous, Access::Read),
                BufferBinding::storage(1, next, Access::Read),
                BufferBinding::storage(2, output, Access::Write),
                BufferBinding::storage(3, dimensions, Access::Read),
                BufferBinding::storage(4, check_flags, Access::Write),
            ],
            workgroups: groups,
            parameters: vec![],
        })?;
        let repeat_reduce = graph.add_buffer_compute_pass(BufferComputePass {
            label: "reduce repeated object component convergence flags".into(),
            shader: reduce,
            reads: vec![check_flags],
            writes: vec![output],
            bindings: vec![
                BufferBinding::storage(0, check_flags, Access::Read),
                BufferBinding::storage(1, output, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })?;
        repeat_passes.extend([repeat_check, repeat_reduce]);
        let pixel_count = u64::from(count - 1);
        graph.register_runtime_repeat_region(fluxen_gpu::RuntimeRepeatRegion {
            initial_passes: vec![initial_check, initial_reduce],
            passes: repeat_passes,
            condition_buffer: output,
            condition_offset: pixel_count * 4,
            rounds_per_chunk,
            chunks_per_submission: if pointer_jump { 1 } else { 4 },
            maximum_repeats: pixel_count
                .saturating_sub(u64::from(iterations))
                .div_ceil(u64::from(rounds_per_chunk))
                .max(1),
        })?;
    }
    Ok(output)
}

/// Adds one GPU marker to every converged foreground component without an existing peak.
///
/// `distance` is an RGBA32Float smoothed distance map, `peaks` is an equal-sized RGBA8 mask,
/// and `components` is the checked buffer from [`add_object_components_to_graph`]. The highest
/// distance wins, with ties resolved by the first row-major pixel. If component labeling did not
/// converge, the returned mask is empty and the component status remains nonzero; callers must
/// check that status before consuming the result. No host round-trip occurs between passes.
pub fn add_object_marker_fallback_to_graph(
    graph: &mut RenderGraph,
    distance: TextureId,
    peaks: TextureId,
    components: fluxen_gpu::BufferId,
) -> Result<TextureId, ObjectThresholdError> {
    use fluxen_core::{BufferDesc, BufferUsage};
    use fluxen_gpu::{Access, BufferBinding, BufferComputePass, MixedComputePass};
    let dist = graph
        .texture_desc(distance)
        .ok_or(GraphError::UnknownTexture { texture: distance })?;
    let peak = graph
        .texture_desc(peaks)
        .ok_or(GraphError::UnknownTexture { texture: peaks })?;
    if dist.dimension != ResourceDimension::D2
        || dist.format != PixelFormat::Rgba32Float
        || peak.dimension != ResourceDimension::D2
        || peak.format != PixelFormat::Rgba8
        || peak.extent != dist.extent
    {
        return Err(ObjectThresholdError::UnsupportedInput);
    }
    let count = dist
        .extent
        .width
        .checked_mul(dist.extent.height)
        .and_then(|n| n.checked_add(1))
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let component_desc = graph
        .buffer_desc(components)
        .ok_or(GraphError::UnknownBuffer { buffer: components })?;
    if component_desc.size != u64::from(count) * 4
        || !component_desc.usage.contains(BufferUsage::STORAGE)
    {
        return Err(ObjectThresholdError::InvalidRange);
    }
    let stats = graph.create_buffer(BufferDesc::new(
        u64::from(count - 1) * 12,
        BufferUsage::STORAGE,
    ))?;
    let init = ShaderId::new("motionforge.object_marker_stats_init");
    graph.register_wgsl(
        init.clone(),
        include_str!("shaders/object_marker_stats_init.wgsl"),
    )?;
    graph.add_buffer_compute_pass(BufferComputePass {
        label: "initialize marker statistics".into(),
        shader: init,
        reads: vec![],
        writes: vec![stats],
        bindings: vec![BufferBinding::storage(0, stats, Access::Write)],
        workgroups: linear_workgroups_2d(count - 1, 64),
        parameters: vec![],
    })?;
    let groups = [
        peak.extent.width.div_ceil(16),
        peak.extent.height.div_ceil(16),
        1,
    ];
    for (name, label, source, input) in [
        (
            "motionforge.object_marker_peaks",
            "collect component peaks",
            include_str!("shaders/object_marker_collect_peaks.wgsl"),
            peaks,
        ),
        (
            "motionforge.object_marker_max",
            "collect component maximum",
            include_str!("shaders/object_marker_collect_max.wgsl"),
            distance,
        ),
        (
            "motionforge.object_marker_argmax",
            "select component maximum",
            include_str!("shaders/object_marker_argmax.wgsl"),
            distance,
        ),
    ] {
        let shader = ShaderId::new(name);
        graph.register_wgsl(shader.clone(), source)?;
        graph.add_mixed_compute_pass(MixedComputePass {
            label: label.into(),
            shader,
            reads: vec![input],
            writes: vec![],
            buffer_bindings: vec![
                BufferBinding::storage(1, components, Access::Read),
                BufferBinding::storage(2, stats, Access::ReadWrite),
            ],
            buffer_reads: vec![components, stats],
            buffer_writes: vec![stats],
            workgroups: groups,
            parameters: vec![],
        })?;
    }
    let output = graph.create_texture(TextureDesc::rgba8_2d(
        peak.extent.width,
        peak.extent.height,
        TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
    ))?;
    let shader = ShaderId::new("motionforge.object_marker_fallback");
    graph.register_wgsl(
        shader.clone(),
        include_str!("shaders/object_marker_fallback.wgsl"),
    )?;
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "apply marker fallback".into(),
        shader,
        reads: vec![peaks],
        writes: vec![output],
        buffer_bindings: vec![
            BufferBinding::storage(2, components, Access::Read),
            BufferBinding::storage(3, stats, Access::ReadWrite),
        ],
        buffer_reads: vec![components, stats],
        buffer_writes: vec![stats],
        workgroups: groups,
        parameters: vec![],
    })?;
    Ok(output)
}

/// Declares a bounded GPU marker watershed on a binary foreground mask.
///
/// `markers` is the checked component-label buffer from [`add_object_components_to_graph`]
/// applied to a marker mask. Four-connected wavefronts compete in synchronous ping-pong passes;
/// meeting labels become `u32::MAX` boundaries. Background is 1, object labels are marker
/// labels plus one, and zero means unreached. The returned buffer contains one value per pixel
/// followed by a status: 0 converged, 1 iteration budget exhausted, 2 component or marker labeling did not
/// converge, 4 no markers for non-empty foreground, or 3 foreground pixels remained unreached after propagation stopped. Callers must
/// inspect the status. The algorithm is deterministic but does not claim OpenCV pixel parity.
pub fn add_object_watershed_to_graph(
    graph: &mut RenderGraph,
    foreground: TextureId,
    markers: fluxen_gpu::BufferId,
    components: fluxen_gpu::BufferId,
    iterations: u32,
) -> Result<fluxen_gpu::BufferId, ObjectThresholdError> {
    add_object_watershed_internal(
        graph, foreground, markers, components, iterations, false, 4, 1,
    )
}

/// Declares one GPU Jacobi page update for a packed watershed label page.
///
/// The input must be an RGBA8 texture with a one-pixel halo around the requested core. Each texel
/// encodes one little-endian `u32` label in its four channels. The operation reads only that
/// immutable input generation and writes exactly one `u32` per core pixel to a storage buffer.
/// Pixels outside the source image must be encoded as background label `1` in the halo. This
/// primitive does not provide generation scheduling, status reduction, or out-of-core storage by
/// itself.
pub fn add_object_watershed_jacobi_page_to_graph(
    graph: &mut RenderGraph,
    packed_labels_with_halo: TextureId,
    core_width: u32,
    core_height: u32,
) -> Result<BufferId, ObjectThresholdError> {
    if core_width == 0 || core_height == 0 {
        return Err(ObjectThresholdError::InvalidRange);
    }
    let desc = graph
        .texture_desc(packed_labels_with_halo)
        .ok_or(GraphError::UnknownTexture {
            texture: packed_labels_with_halo,
        })?;
    if desc.dimension != ResourceDimension::D2
        || desc.format != PixelFormat::Rgba8
        || desc.extent.width
            != core_width
                .checked_add(2)
                .ok_or(ObjectThresholdError::InvalidRange)?
        || desc.extent.height
            != core_height
                .checked_add(2)
                .ok_or(ObjectThresholdError::InvalidRange)?
    {
        return Err(ObjectThresholdError::UnsupportedInput);
    }
    let pixel_count = core_width
        .checked_mul(core_height)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let output_bytes = u64::from(pixel_count)
        .checked_mul(4)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let output = graph.create_buffer(BufferDesc::new(
        output_bytes,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC,
    ))?;
    let shader = ShaderId::new("motionforge.object_watershed.jacobi_page");
    graph.register_wgsl(
        shader.clone(),
        include_str!("shaders/object_watershed_jacobi_page.wgsl"),
    )?;
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "propagate one immutable watershed page generation".into(),
        shader,
        reads: vec![packed_labels_with_halo],
        writes: vec![],
        buffer_bindings: vec![BufferBinding::storage(1, output, Access::Write)],
        buffer_reads: vec![],
        buffer_writes: vec![output],
        workgroups: [core_width.div_ceil(16), core_height.div_ceil(16), 1],
        parameters: [core_width, core_height]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect(),
    })?;
    Ok(output)
}

/// Declares one experimental layered-frontier watershed page update.
///
/// The single RGBA8 input packs a state page with halo above an equally sized frontier page with
/// halo. The storage output contains interleaved `(next_state, next_frontier)` little-endian `u32`
/// pairs for each core pixel. This candidate is available only to internal validation builds;
/// it does not schedule generations or replace the production Jacobi recurrence.
#[cfg(feature = "internal-candidate-tests")]
pub fn add_object_watershed_frontier_page_to_graph(
    graph: &mut RenderGraph,
    packed_state_and_frontier_with_halo: TextureId,
    core_width: u32,
    core_height: u32,
) -> Result<BufferId, ObjectThresholdError> {
    if core_width == 0 || core_height == 0 {
        return Err(ObjectThresholdError::InvalidRange);
    }
    let desc = graph
        .texture_desc(packed_state_and_frontier_with_halo)
        .ok_or(GraphError::UnknownTexture {
            texture: packed_state_and_frontier_with_halo,
        })?;
    let input_width = core_width
        .checked_add(2)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let state_page_height = core_height
        .checked_add(2)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let stacked_height = state_page_height
        .checked_mul(2)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    if desc.dimension != ResourceDimension::D2
        || desc.format != PixelFormat::Rgba8
        || desc.extent.width != input_width
        || desc.extent.height != stacked_height
    {
        return Err(ObjectThresholdError::UnsupportedInput);
    }
    let pixel_count = core_width
        .checked_mul(core_height)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let output_bytes = u64::from(pixel_count)
        .checked_mul(8)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let output = graph.create_buffer(BufferDesc::new(
        output_bytes,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC,
    ))?;
    let shader = ShaderId::new("motionforge.object_watershed.frontier_page");
    graph.register_wgsl(
        shader.clone(),
        include_str!("shaders/object_watershed_frontier_page.wgsl"),
    )?;
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "propagate one experimental layered-frontier page generation".into(),
        shader,
        reads: vec![packed_state_and_frontier_with_halo],
        writes: vec![],
        buffer_bindings: vec![BufferBinding::storage(1, output, Access::Write)],
        buffer_reads: vec![],
        buffer_writes: vec![output],
        workgroups: [core_width.div_ceil(16), core_height.div_ceil(16), 1],
        parameters: [core_width, core_height, state_page_height]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect(),
    })?;
    Ok(output)
}

/// Declares an Object Marker watershed that a graph session continues until its status is stable.
///
/// `chunk_iterations` controls the initial synchronous work and remains bounded by the same
/// low-level limit as [`add_object_watershed_to_graph`]. A `GraphSession` recognizes the registered
/// repeat region and schedules further chunks only when the returned status is 1. Direct executor
/// users still execute the graph's declared chunks once and must inspect the status.
pub fn add_object_watershed_to_graph_until_converged(
    graph: &mut RenderGraph,
    foreground: TextureId,
    markers: fluxen_gpu::BufferId,
    components: fluxen_gpu::BufferId,
    chunk_iterations: u32,
) -> Result<fluxen_gpu::BufferId, ObjectThresholdError> {
    add_object_watershed_internal(
        graph,
        foreground,
        markers,
        components,
        chunk_iterations,
        true,
        4,
        1,
    )
}

/// Declares a convergent watershed graph with a chosen number of repeat chunks per submission.
///
/// The group size changes only how often the graph checks convergence. It does not alter the
/// initialization, chunk size, or synchronous Jacobi recurrence.
#[doc(hidden)]
pub fn add_object_watershed_to_graph_until_converged_with_submission_group(
    graph: &mut RenderGraph,
    foreground: TextureId,
    markers: fluxen_gpu::BufferId,
    components: fluxen_gpu::BufferId,
    chunk_iterations: u32,
    chunks_per_submission: std::num::NonZeroU32,
) -> Result<fluxen_gpu::BufferId, ObjectThresholdError> {
    add_object_watershed_internal(
        graph,
        foreground,
        markers,
        components,
        chunk_iterations,
        true,
        chunks_per_submission.get(),
        1,
    )
}

/// Adds an internal two-generation resident Jacobi watershed candidate.
///
/// This candidate preserves the synchronous recurrence by loading a two-pixel halo for each
/// 16×16 output tile and advancing two local ping-pong generations before writing the tile core.
#[cfg(feature = "internal-candidate-tests")]
#[doc(hidden)]
pub fn add_object_watershed_to_graph_with_temporal_block(
    graph: &mut RenderGraph,
    foreground: TextureId,
    markers: fluxen_gpu::BufferId,
    components: fluxen_gpu::BufferId,
    iterations: u32,
    temporal_steps: u32,
) -> Result<fluxen_gpu::BufferId, ObjectThresholdError> {
    if temporal_steps != 2 {
        return Err(ObjectThresholdError::InvalidRange);
    }
    add_object_watershed_internal(
        graph,
        foreground,
        markers,
        components,
        iterations,
        false,
        1,
        temporal_steps,
    )
}

/// Adds an internal two-generation resident Jacobi watershed candidate that repeats to stability.
#[cfg(feature = "internal-candidate-tests")]
#[doc(hidden)]
pub fn add_object_watershed_to_graph_until_converged_with_temporal_block(
    graph: &mut RenderGraph,
    foreground: TextureId,
    markers: fluxen_gpu::BufferId,
    components: fluxen_gpu::BufferId,
    chunk_iterations: u32,
    chunks_per_submission: std::num::NonZeroU32,
    temporal_steps: u32,
) -> Result<fluxen_gpu::BufferId, ObjectThresholdError> {
    if temporal_steps != 2 {
        return Err(ObjectThresholdError::InvalidRange);
    }
    add_object_watershed_internal(
        graph,
        foreground,
        markers,
        components,
        chunk_iterations,
        true,
        chunks_per_submission.get(),
        temporal_steps,
    )
}

#[allow(clippy::too_many_arguments)]
fn add_object_watershed_internal(
    graph: &mut RenderGraph,
    foreground: TextureId,
    markers: fluxen_gpu::BufferId,
    components: fluxen_gpu::BufferId,
    iterations: u32,
    runtime_convergence: bool,
    chunks_per_submission: u32,
    temporal_steps: u32,
) -> Result<fluxen_gpu::BufferId, ObjectThresholdError> {
    use fluxen_core::{BufferDesc, BufferUsage};
    use fluxen_gpu::{Access, BufferBinding, BufferComputePass, MixedComputePass};
    if ![1, 2].contains(&temporal_steps)
        || !(1..=MAX_OBJECT_GRAPH_ITERATIONS).contains(&iterations)
        || !iterations.is_multiple_of(temporal_steps)
        || (runtime_convergence && 64 % temporal_steps != 0)
    {
        return Err(ObjectThresholdError::InvalidIterationBudget {
            iterations,
            maximum: MAX_OBJECT_GRAPH_ITERATIONS,
        });
    }
    let desc = graph
        .texture_desc(foreground)
        .ok_or(GraphError::UnknownTexture {
            texture: foreground,
        })?;
    if desc.dimension != ResourceDimension::D2 || desc.format != PixelFormat::Rgba8 {
        return Err(ObjectThresholdError::UnsupportedInput);
    }
    let count = desc
        .extent
        .width
        .checked_mul(desc.extent.height)
        .and_then(|n| n.checked_add(1))
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let marker_desc = graph
        .buffer_desc(markers)
        .ok_or(GraphError::UnknownBuffer { buffer: markers })?;
    if marker_desc.size != u64::from(count) * 4 || !marker_desc.usage.contains(BufferUsage::STORAGE)
    {
        return Err(ObjectThresholdError::InvalidRange);
    }
    let component_desc = graph
        .buffer_desc(components)
        .ok_or(GraphError::UnknownBuffer { buffer: components })?;
    if component_desc.size != u64::from(count) * 4
        || !component_desc.usage.contains(BufferUsage::STORAGE)
    {
        return Err(ObjectThresholdError::InvalidRange);
    }
    let bytes = u64::from(count - 1) * 4;
    let usage = BufferUsage::STORAGE | BufferUsage::COPY_SRC;
    let mut current = graph.create_buffer(BufferDesc::new(bytes, usage))?;
    let mut previous = graph.create_buffer(BufferDesc::new(bytes, usage))?;
    let dimensions = graph.create_buffer(BufferDesc::new(
        8,
        BufferUsage::STORAGE | BufferUsage::COPY_DST,
    ))?;
    graph.add_buffer_upload(
        dimensions,
        [desc.extent.width, desc.extent.height]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect(),
    )?;
    let groups = [
        desc.extent.width.div_ceil(16),
        desc.extent.height.div_ceil(16),
        1,
    ];
    let initialize = ShaderId::new("motionforge.object_watershed_init");
    graph.register_wgsl(
        initialize.clone(),
        include_str!("shaders/object_watershed_init.wgsl"),
    )?;
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "initialize object watershed".into(),
        shader: initialize,
        reads: vec![foreground],
        writes: vec![],
        buffer_bindings: vec![
            BufferBinding::storage(1, markers, Access::Read),
            BufferBinding::storage(2, current, Access::Write),
        ],
        buffer_reads: vec![markers],
        buffer_writes: vec![current],
        workgroups: groups,
        parameters: vec![],
    })?;
    let propagate = if temporal_steps == 1 {
        ShaderId::new("motionforge.object_watershed_propagate")
    } else {
        ShaderId::new("motionforge.object_watershed.temporal2")
    };
    graph.register_wgsl(
        propagate.clone(),
        if temporal_steps == 1 {
            include_str!("shaders/object_watershed_propagate.wgsl")
        } else {
            include_str!("shaders/object_watershed_temporal2.wgsl")
        },
    )?;
    let add_round = |graph: &mut RenderGraph,
                     current: fluxen_gpu::BufferId,
                     previous: fluxen_gpu::BufferId,
                     iteration: u32|
     -> Result<_, ObjectThresholdError> {
        graph
            .add_buffer_compute_pass(BufferComputePass {
                label: format!("object watershed iteration {iteration}"),
                shader: propagate.clone(),
                reads: vec![current, dimensions],
                writes: vec![previous],
                bindings: vec![
                    BufferBinding::storage(0, current, Access::Read),
                    BufferBinding::storage(1, previous, Access::Write),
                    BufferBinding::storage(2, dimensions, Access::Read),
                ],
                workgroups: groups,
                parameters: vec![],
            })
            .map_err(ObjectThresholdError::from)
    };
    for iteration in (0..iterations).step_by(temporal_steps as usize) {
        add_round(graph, current, previous, iteration)?;
        std::mem::swap(&mut current, &mut previous);
    }
    let rounds_per_chunk = if runtime_convergence {
        let chunk = iterations.clamp(64, 256);
        chunk + (chunk % 2)
    } else {
        0
    };
    let output = graph.create_buffer(BufferDesc::new(u64::from(count) * 4, usage))?;
    let check = ShaderId::new("motionforge.object_watershed_check");
    graph.register_wgsl(
        check.clone(),
        include_str!("shaders/object_watershed_check.wgsl"),
    )?;
    let reduce = ShaderId::new("motionforge.object_watershed_check_reduce");
    graph.register_wgsl(
        reduce.clone(),
        include_str!("shaders/object_watershed_check_reduce.wgsl"),
    )?;
    let check_flags = graph.create_buffer(BufferDesc::new(
        u64::from(groups[0]) * u64::from(groups[1]) * 4,
        BufferUsage::STORAGE,
    ))?;
    let initial_status_passes = add_object_watershed_status_passes(
        graph,
        current,
        previous,
        markers,
        components,
        dimensions,
        output,
        check_flags,
        groups,
        &check,
        &reduce,
        "initial",
    )?;
    let mut repeat_passes = Vec::new();
    for iteration in (0..rounds_per_chunk).step_by(temporal_steps as usize) {
        repeat_passes.push(add_round(graph, current, previous, iterations + iteration)?);
        std::mem::swap(&mut current, &mut previous);
    }
    if runtime_convergence {
        let repeated_status_passes = add_object_watershed_status_passes(
            graph,
            current,
            previous,
            markers,
            components,
            dimensions,
            output,
            check_flags,
            groups,
            &check,
            &reduce,
            "repeat",
        )?;
        repeat_passes.extend(repeated_status_passes);
        let pixel_count = u64::from(count - 1);
        graph.register_runtime_repeat_region(fluxen_gpu::RuntimeRepeatRegion {
            initial_passes: initial_status_passes.to_vec(),
            passes: repeat_passes,
            condition_buffer: output,
            condition_offset: pixel_count * 4,
            rounds_per_chunk,
            chunks_per_submission,
            maximum_repeats: pixel_count.div_ceil(u64::from(rounds_per_chunk)) + 1,
        })?;
    }
    Ok(output)
}

#[allow(clippy::too_many_arguments)]
fn add_object_watershed_status_passes(
    graph: &mut RenderGraph,
    current: BufferId,
    previous: BufferId,
    markers: BufferId,
    components: BufferId,
    dimensions: BufferId,
    output: BufferId,
    check_flags: BufferId,
    groups: [u32; 3],
    check: &ShaderId,
    reduce: &ShaderId,
    phase: &str,
) -> Result<[fluxen_gpu::PassId; 2], ObjectThresholdError> {
    let check_pass = graph.add_buffer_compute_pass(BufferComputePass {
        label: format!("{phase} object watershed convergence check"),
        shader: check.clone(),
        reads: vec![current, previous, markers, dimensions, components],
        writes: vec![output, check_flags],
        bindings: vec![
            BufferBinding::storage(0, current, Access::Read),
            BufferBinding::storage(1, previous, Access::Read),
            BufferBinding::storage(2, markers, Access::Read),
            BufferBinding::storage(3, output, Access::Write),
            BufferBinding::storage(4, dimensions, Access::Read),
            BufferBinding::storage(5, components, Access::Read),
            BufferBinding::storage(6, check_flags, Access::Write),
        ],
        workgroups: groups,
        parameters: vec![],
    })?;
    let reduce_pass = graph.add_buffer_compute_pass(BufferComputePass {
        label: format!("{phase} object watershed status reduction"),
        shader: reduce.clone(),
        reads: vec![check_flags, markers, components],
        writes: vec![output],
        bindings: vec![
            BufferBinding::storage(0, check_flags, Access::Read),
            BufferBinding::storage(1, markers, Access::Read),
            BufferBinding::storage(2, components, Access::Read),
            BufferBinding::storage(3, output, Access::Write),
        ],
        workgroups: [1, 1, 1],
        parameters: vec![],
    })?;
    Ok([check_pass, reduce_pass])
}

/// Adds a GPU hole fill using four-connected background and a bounded component budget.
///
/// Returns the opaque RGBA8 mask and a checked component buffer. The last `u32` of that buffer
/// is zero only when component labeling converged; on nonzero status the returned mask is black
/// and must not be used. No host readback occurs between the passes.
pub fn add_object_fill_holes_to_graph(
    graph: &mut RenderGraph,
    mask: TextureId,
    iterations: u32,
) -> Result<(TextureId, fluxen_gpu::BufferId), ObjectThresholdError> {
    use fluxen_core::{BufferDesc, BufferUsage};
    use fluxen_gpu::{Access, BufferBinding, BufferComputePass, MixedComputePass};
    if !(1..=MAX_OBJECT_GRAPH_ITERATIONS).contains(&iterations) {
        return Err(ObjectThresholdError::InvalidIterationBudget {
            iterations,
            maximum: MAX_OBJECT_GRAPH_ITERATIONS,
        });
    }
    let desc = graph
        .texture_desc(mask)
        .ok_or(GraphError::UnknownTexture { texture: mask })?;
    if desc.dimension != ResourceDimension::D2 || desc.format != PixelFormat::Rgba8 {
        return Err(ObjectThresholdError::UnsupportedInput);
    }
    let count = desc
        .extent
        .width
        .checked_mul(desc.extent.height)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let groups = [
        desc.extent.width.div_ceil(16),
        desc.extent.height.div_ceil(16),
        1,
    ];
    let inverted = graph.create_texture(TextureDesc::rgba8_2d(
        desc.extent.width,
        desc.extent.height,
        TextureUsage::STORAGE | TextureUsage::SAMPLED,
    ))?;
    let shader = ShaderId::new("motionforge.object_mask_invert");
    graph.register_wgsl(
        shader.clone(),
        include_str!("shaders/object_mask_invert.wgsl"),
    )?;
    graph.add_compute_pass(ComputePass {
        label: "invert object mask".into(),
        shader,
        reads: vec![mask],
        writes: vec![inverted],
        workgroups: groups,
        parameters: vec![],
    })?;
    let labels =
        add_object_components_with_connectivity(graph, inverted, iterations, 4, false, false)?;
    let flags = graph.create_buffer(BufferDesc::new(u64::from(count) * 4, BufferUsage::STORAGE))?;
    let init = ShaderId::new("motionforge.object_hole_flags_init");
    graph.register_wgsl(
        init.clone(),
        include_str!("shaders/object_hole_flags_init.wgsl"),
    )?;
    graph.add_buffer_compute_pass(BufferComputePass {
        label: "initialize hole flags".into(),
        shader: init,
        reads: vec![],
        writes: vec![flags],
        bindings: vec![BufferBinding::storage(0, flags, Access::Write)],
        workgroups: [count.div_ceil(64), 1, 1],
        parameters: vec![],
    })?;
    let mark = ShaderId::new("motionforge.object_hole_border");
    graph.register_wgsl(
        mark.clone(),
        include_str!("shaders/object_hole_border.wgsl"),
    )?;
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "mark exterior components".into(),
        shader: mark,
        reads: vec![mask],
        writes: vec![],
        buffer_bindings: vec![
            BufferBinding::storage(1, labels, Access::Read),
            BufferBinding::storage(2, flags, Access::ReadWrite),
        ],
        buffer_reads: vec![labels, flags],
        buffer_writes: vec![flags],
        workgroups: groups,
        parameters: vec![],
    })?;
    let output = graph.create_texture(TextureDesc::rgba8_2d(
        desc.extent.width,
        desc.extent.height,
        TextureUsage::STORAGE | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
    ))?;
    let apply = ShaderId::new("motionforge.object_hole_fill");
    graph.register_wgsl(apply.clone(), include_str!("shaders/object_hole_fill.wgsl"))?;
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "fill interior holes".into(),
        shader: apply,
        reads: vec![mask],
        writes: vec![output],
        buffer_bindings: vec![
            BufferBinding::storage(2, labels, Access::Read),
            BufferBinding::storage(3, flags, Access::ReadWrite),
        ],
        buffer_reads: vec![labels, flags],
        buffer_writes: vec![flags],
        workgroups: groups,
        parameters: vec![],
    })?;
    Ok((output, labels))
}

/// Adds an eight-neighbor GPU boundary mask for a binary RGBA8 foreground image.
///
/// Foreground pixels adjacent to background or the image edge are white, and all others are
/// black. Fill holes first when only outer boundaries are wanted. This unordered pixel mask is
/// not an ordered polygon and does not perform Douglas–Peucker simplification.
pub fn add_object_boundary_to_graph(
    graph: &mut RenderGraph,
    input: TextureId,
) -> Result<TextureId, ObjectThresholdError> {
    let desc = graph
        .texture_desc(input)
        .ok_or(GraphError::UnknownTexture { texture: input })?;
    if desc.dimension != ResourceDimension::D2 || desc.format != PixelFormat::Rgba8 {
        return Err(ObjectThresholdError::UnsupportedInput);
    }
    let output = graph.create_texture(TextureDesc::rgba8_2d(
        desc.extent.width,
        desc.extent.height,
        TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
    ))?;
    let shader = ShaderId::new("motionforge.object_boundary");
    graph.register_wgsl(shader.clone(), include_str!("shaders/object_boundary.wgsl"))?;
    graph.add_compute_pass(ComputePass {
        label: "object boundary mask".into(),
        shader,
        reads: vec![input],
        writes: vec![output],
        workgroups: [
            desc.extent.width.div_ceil(16),
            desc.extent.height.div_ceil(16),
            1,
        ],
        parameters: vec![],
    })?;
    Ok(output)
}

/// GPU edge records for deterministic cell-boundary cycles.
///
/// The readback contains two `u32` words per pixel-side slot in row-major order. Active corners
/// store `(cycle_id, rank)` with the full `u32` rank domain. Inactive slots use
/// `(u32::MAX, 0)`; pipeline errors use `(u32::MAX - 2, error_code)`. Each foreground pixel
/// contributes at most four directed cell edges. The GPU computes cycle identity, rank, and corner
/// compaction; host code groups records by cycle and rank, then computes exact signed area from
/// integer corners.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuObjectContourEdges {
    /// Storage buffer containing fixed-slot records or versioned compact contour records.
    pub buffer: BufferId,
    /// Maximum byte range declared for the selected contour representation.
    pub byte_len: u64,
    /// Input image width.
    pub width: u32,
    /// Input image height.
    pub height: u32,
    /// Optional source watershed labels used to separate edge cycles by label.
    pub label_buffer: Option<BufferId>,
}

const COMPACT_CONTOUR_MAGIC: u32 = 0xffff_fffc;
const COMPACT_CONTOUR_VERSION: u32 = 1;

fn contour_point_for_slot(slot: usize, x: u32, y: u32) -> GpuContourPoint {
    match slot % 4 {
        0 => GpuContourPoint { x, y },
        1 => GpuContourPoint { x: x + 1, y },
        2 => GpuContourPoint { x: x + 1, y: y + 1 },
        _ => GpuContourPoint { x, y: y + 1 },
    }
}

/// A grid-corner coordinate returned by the GPU cell-edge contour path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuContourPoint {
    /// Horizontal coordinate on the pixel-cell grid.
    pub x: u32,
    /// Vertical coordinate on the pixel-cell grid.
    pub y: u32,
}

/// One closed GPU-ranked cell-edge ring.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuContourRing {
    /// Canonical GPU edge-slot identity for this ring.
    pub cycle_id: u32,
    /// Corners in GPU-computed forward boundary order; first point is not repeated.
    pub vertices: Vec<GpuContourPoint>,
    /// Signed twice-area in integer grid units. Outer and hole rings have opposite signs.
    pub signed_area2: i32,
    /// Watershed label for a per-label cycle, or `None` for a binary-mask cycle.
    pub label: Option<u32>,
}

/// Malformed or incomplete GPU contour edge readback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuContourDecodeError {
    /// Readback byte count did not match the graph-declared dimensions.
    WordCount {
        /// Number of words required by the graph-declared readback capacity.
        expected: usize,
        /// Number of words received in the readback.
        actual: usize,
    },
    /// GPU marked a pipeline stage as non-converged or invalid.
    InvalidEdgeState {
        /// Index of the affected record in the readback buffer.
        slot: usize,
        /// State word reported by the GPU for the affected edge.
        state: u32,
    },
    /// A ring record had inconsistent area or repeated ordering rank.
    InvalidRing {
        /// Cycle ID of the malformed ring.
        cycle_id: u32,
    },
    /// Per-label decoding requires the label buffer to be included in the same readback batch.
    MissingLabels,
    /// A label buffer was supplied to a binary-mask result.
    UnexpectedLabels,
    /// Label readback size did not match image dimensions plus the status word.
    LabelWordCount {
        /// Number of label words required, including the status word.
        expected: usize,
        /// Number of label words received in the readback.
        actual: usize,
    },
    /// Watershed label status was nonzero.
    InvalidLabelStatus {
        /// Status word returned by the upstream GPU operation.
        status: u32,
    },
}

impl std::fmt::Display for GpuContourDecodeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WordCount { expected, actual } => {
                write!(
                    formatter,
                    "contour readback has {actual} words; expected {expected}"
                )
            }
            Self::InvalidEdgeState { slot, state } => {
                write!(
                    formatter,
                    "contour edge {slot} has invalid GPU state {state}"
                )
            }
            Self::InvalidRing { cycle_id } => {
                write!(
                    formatter,
                    "contour ring {cycle_id} has inconsistent edge records"
                )
            }
            Self::MissingLabels => {
                write!(formatter, "per-label contour readback is missing labels")
            }
            Self::UnexpectedLabels => write!(formatter, "binary contour readback received labels"),
            Self::LabelWordCount { expected, actual } => write!(
                formatter,
                "contour label readback has {actual} words; expected {expected}"
            ),
            Self::InvalidLabelStatus { status } => {
                write!(formatter, "watershed label status is {status}")
            }
        }
    }
}

impl std::error::Error for GpuContourDecodeError {}

impl GpuObjectContourEdges {
    /// Groups and materializes fixed-slot or compact GPU-ranked records into ordered contour rings.
    ///
    /// Compact records are recognized by their versioned header and may be shorter than this
    /// descriptor's fixed-capacity `byte_len`. Cycle IDs, corner selection, and order come from
    /// GPU-computed records. A non-success edge state rejects the entire readback.
    pub fn decode(
        &self,
        words: &[u32],
        label_words: Option<&[u32]>,
    ) -> Result<Vec<GpuContourRing>, GpuContourDecodeError> {
        let labels = match (self.label_buffer, label_words) {
            (Some(_), Some(labels)) => {
                let expected = self.width as usize * self.height as usize + 1;
                if labels.len() != expected {
                    return Err(GpuContourDecodeError::LabelWordCount {
                        expected,
                        actual: labels.len(),
                    });
                }
                if labels[expected - 1] != 0 {
                    return Err(GpuContourDecodeError::InvalidLabelStatus {
                        status: labels[expected - 1],
                    });
                }
                Some(labels)
            }
            (Some(_), None) => return Err(GpuContourDecodeError::MissingLabels),
            (None, Some(_)) => return Err(GpuContourDecodeError::UnexpectedLabels),
            (None, None) => None,
        };
        let pixel_count = self.width as usize * self.height as usize;
        let expected_words = pixel_count.saturating_mul(8);
        let mut records = Vec::<(u32, u32, GpuContourPoint, Option<u32>)>::new();
        if words.len() == expected_words {
            for (slot, record) in words.as_chunks::<2>().0.iter().enumerate() {
                match record[0] {
                    u32::MAX if record[1] == 0 => continue,
                    u32::MAX => {
                        return Err(GpuContourDecodeError::InvalidEdgeState {
                            slot,
                            state: record[1],
                        });
                    }
                    cycle_id if cycle_id == u32::MAX - 2 => {
                        return Err(GpuContourDecodeError::InvalidEdgeState {
                            slot,
                            state: record[1],
                        });
                    }
                    cycle_id if cycle_id == u32::MAX - 1 => {
                        return Err(GpuContourDecodeError::InvalidEdgeState { slot, state: 1 });
                    }
                    _ => {}
                }
                let pixel = slot / 4;
                let x = (pixel % self.width as usize) as u32;
                let y = (pixel / self.width as usize) as u32;
                let point = contour_point_for_slot(slot, x, y);
                let label = labels.map(|labels| labels[pixel]);
                if label.is_some_and(|label| label <= 1 || label == u32::MAX) {
                    return Err(GpuContourDecodeError::InvalidRing {
                        cycle_id: record[0],
                    });
                }
                records.push((record[0], record[1], point, label));
            }
        } else if words.first() == Some(&COMPACT_CONTOUR_MAGIC) {
            const COMPACT_HEADER_WORDS: usize = 5;
            if labels.is_none()
                || words.len() < COMPACT_HEADER_WORDS
                || words[1] != COMPACT_CONTOUR_VERSION
                || !(words.len() - COMPACT_HEADER_WORDS).is_multiple_of(3)
                || words.len().saturating_mul(4) as u64 > self.byte_len
            {
                return Err(GpuContourDecodeError::WordCount {
                    expected: expected_words,
                    actual: words.len(),
                });
            }
            if words[3] != 0 {
                return Err(GpuContourDecodeError::InvalidEdgeState {
                    slot: words[4] as usize,
                    state: words[3],
                });
            }
            let capacity = (words.len() - COMPACT_HEADER_WORDS) / 3;
            let count = usize::try_from(words[2]).unwrap_or(usize::MAX);
            if count > capacity {
                return Err(GpuContourDecodeError::WordCount {
                    expected: COMPACT_HEADER_WORDS + capacity * 3,
                    actual: words.len(),
                });
            }
            let (compact_records, _) =
                words[COMPACT_HEADER_WORDS..COMPACT_HEADER_WORDS + count * 3].as_chunks::<3>();
            for record in compact_records {
                let slot = usize::try_from(record[0]).unwrap_or(usize::MAX);
                let cycle_id = record[1];
                let rank = record[2];
                if slot >= pixel_count * 4
                    || cycle_id as usize >= pixel_count * 4
                    || rank as usize >= pixel_count * 4
                {
                    return Err(GpuContourDecodeError::InvalidRing { cycle_id });
                }
                let pixel = slot / 4;
                let x = (pixel % self.width as usize) as u32;
                let y = (pixel / self.width as usize) as u32;
                let point = contour_point_for_slot(slot, x, y);
                let label = Some(labels.expect("compact contours require labels")[pixel]);
                if label.is_some_and(|label| label <= 1 || label == u32::MAX) {
                    return Err(GpuContourDecodeError::InvalidRing { cycle_id });
                }
                records.push((cycle_id, rank, point, label));
            }
        } else {
            return Err(GpuContourDecodeError::WordCount {
                expected: expected_words,
                actual: words.len(),
            });
        }
        records.sort_unstable_by_key(|(cycle_id, rank, _, _)| (*cycle_id, *rank));
        let mut output = Vec::new();
        let mut start = 0;
        while start < records.len() {
            let cycle_id = records[start].0;
            let mut end = start + 1;
            while end < records.len() && records[end].0 == cycle_id {
                end += 1;
            }
            let cycle = &records[start..end];
            let label = cycle[0].3;
            if cycle.iter().enumerate().any(|(index, record)| {
                record.3 != label || (index > 0 && record.1 == cycle[index - 1].1)
            }) {
                return Err(GpuContourDecodeError::InvalidRing { cycle_id });
            }
            let vertices = cycle
                .iter()
                .map(|(_, _, point, _)| *point)
                .collect::<Vec<_>>();
            let signed_area2 = vertices
                .iter()
                .zip(vertices.iter().cycle().skip(1))
                .take(vertices.len())
                .map(|(left, right)| {
                    i64::from(left.x) * i64::from(right.y) - i64::from(right.x) * i64::from(left.y)
                })
                .sum::<i64>();
            let signed_area2 = i32::try_from(signed_area2)
                .map_err(|_| GpuContourDecodeError::InvalidRing { cycle_id })?;
            output.push(GpuContourRing {
                cycle_id,
                vertices,
                signed_area2,
                label,
            });
            start = end;
        }
        Ok(output)
    }
}

/// Declares parallel edge emission and cycle ordering for a binary RGBA8 image.
///
/// Foreground pixels are represented as closed pixel-cell boundaries. At diagonal saddles, the
/// successor rule keeps each foreground cell's boundary on its own ring. Fixed ping-pong passes
/// compute cycle IDs and distances to each canonical edge without host synchronization. The
/// result is a sparse set of active records in a fixed-capacity buffer sized for four possible
/// edges per image pixel; consumers must ignore inactive slots. The selected executor's storage
/// binding and memory limits determine whether the plan can execute. The final readback may be
/// grouped and sorted on the host, but geometry and edge order are computed on the GPU.
/// Full-width successor and contour-rank identities support up to 1,073,741,823 pixels; larger
/// extents return `ContourIndexLimit` before graph mutation. The maximum is
/// `0x3fff_ffff` pixels so four directed edge slots per pixel fit below reserved `u32` sentinels
/// and the largest doubled cell-boundary area fits `i32`. Device resource limits usually impose a
/// much smaller executable extent.
pub fn add_object_contour_edges_to_graph(
    graph: &mut RenderGraph,
    input: TextureId,
) -> Result<GpuObjectContourEdges, ObjectThresholdError> {
    let desc = graph
        .texture_desc(input)
        .ok_or(GraphError::UnknownTexture { texture: input })?;
    if desc.dimension != ResourceDimension::D2 || desc.format != PixelFormat::Rgba8 {
        return Err(ObjectThresholdError::UnsupportedInput);
    }
    add_object_contour_edges_impl(
        graph,
        Some(input),
        desc.extent.width,
        desc.extent.height,
        None,
        false,
        None,
    )
}

/// Declares the scalable cell-edge pipeline for distinct converged watershed labels.
///
/// The label buffer must be storage-readable and copy-readable, and contain one `u32` per pixel
/// followed by the watershed status word.
/// Foreground labels greater than one form independent rings; background and watershed boundary
/// values are excluded. Include `labels` alongside the returned edge buffer in one graph output
/// batch, then pass both readbacks to `GpuObjectContourEdges::decode`.
pub fn add_object_label_contour_edges_to_graph(
    graph: &mut RenderGraph,
    image: TextureId,
    labels: BufferId,
) -> Result<GpuObjectContourEdges, ObjectThresholdError> {
    let desc = graph
        .texture_desc(image)
        .ok_or(GraphError::UnknownTexture { texture: image })?;
    if desc.dimension != ResourceDimension::D2 || desc.format != PixelFormat::Rgba8 {
        return Err(ObjectThresholdError::UnsupportedInput);
    }
    let pixels = desc
        .extent
        .width
        .checked_mul(desc.extent.height)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let label_desc = graph
        .buffer_desc(labels)
        .ok_or(GraphError::UnknownBuffer { buffer: labels })?;
    if label_desc.size != (u64::from(pixels) + 1) * 4
        || !label_desc
            .usage
            .contains(BufferUsage::STORAGE | BufferUsage::COPY_SRC)
    {
        return Err(ObjectThresholdError::InvalidRange);
    }
    add_object_contour_edges_impl(
        graph,
        Some(image),
        desc.extent.width,
        desc.extent.height,
        Some(labels),
        false,
        None,
    )
}

/// Declares cell contours directly from finalized watershed labels without an image texture.
///
/// `labels` must contain one converged watershed label per pixel followed by a zero status word.
/// Background pixels use `1`, object basins use labels greater than `1`, and watershed boundary
/// pixels may use `u32::MAX`; zero/unreached pixels are not valid input. This graph builder checks
/// the buffer descriptor, not its runtime contents, so callers must establish convergence and
/// canonical values. The graph emits one independent ring per object label. Include `labels` and
/// the returned edge buffer in one graph output batch, then pass both readbacks to
/// `GpuObjectContourEdges::decode`.
pub fn add_object_label_contour_edges_from_labels_to_graph(
    graph: &mut RenderGraph,
    width: u32,
    height: u32,
    labels: BufferId,
) -> Result<GpuObjectContourEdges, ObjectThresholdError> {
    let pixels = width
        .checked_mul(height)
        .filter(|pixels| *pixels > 0)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    validate_object_label_buffer(graph, labels, pixels)?;
    add_object_contour_edges_impl(graph, None, width, height, Some(labels), true, None)
}

/// Candidate builder that bounds compact contour records by a caller-proven active-edge count.
///
/// If the GPU emits more corners than this bound, the result header records overflow and decoding
/// rejects the complete output. The descriptor is rejected if its storage would exceed the fixed
/// contour representation. This is intended for experiments where the labels have already been
/// scanned on the host.
#[cfg(feature = "internal-candidate-tests")]
#[doc(hidden)]
pub fn add_object_label_contour_edges_compacted_for_capacity_to_graph(
    graph: &mut RenderGraph,
    width: u32,
    height: u32,
    labels: BufferId,
    maximum_active_edges: u32,
) -> Result<GpuObjectContourEdges, ObjectThresholdError> {
    let pixels = width
        .checked_mul(height)
        .filter(|pixels| *pixels > 0)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    validate_object_label_buffer(graph, labels, pixels)?;
    add_object_contour_edges_impl(
        graph,
        None,
        width,
        height,
        Some(labels),
        true,
        Some(maximum_active_edges),
    )
}

/// Adds a compact cell-contour graph from finalized labels and their host-known active edge slots.
///
/// `labels` must be a storage-readable, copy-readable buffer with one canonical `u32` label per
/// pixel followed by a zero status word. `active_slots` must contain every directed side of each
/// object label (`label > 1 && label != u32::MAX`) that borders a different label or the image
/// exterior, exactly once and in strictly increasing row-major slot order. Each pixel has four
/// directed slots in up, right, down, left order. A well-formed but incomplete list is rejected by
/// the GPU finalizer and `GpuObjectContourEdges::decode` returns `InvalidEdgeState` without
/// publishing partial rings.
///
/// The graph stores successor, cycle, and rank state compactly by active edge count. The returned
/// descriptor uses a versioned packed record buffer sized for at most one record per active slot;
/// include it and `labels` in one ordered output batch and pass the readbacks to
/// `GpuObjectContourEdges::decode`. This builder is useful when the caller already owns finalized
/// labels on the host. The high-level Object Marker session selects it automatically for measured
/// low-perimeter cases and otherwise uses the fixed-capacity solver.
pub fn add_object_label_contour_edges_sparse_slots_to_graph(
    graph: &mut RenderGraph,
    width: u32,
    height: u32,
    labels: BufferId,
    active_slots: &[u32],
) -> Result<GpuObjectContourEdges, ObjectThresholdError> {
    let pixels = width
        .checked_mul(height)
        .filter(|pixels| *pixels > 0)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    validate_object_label_buffer(graph, labels, pixels)?;
    const MAX_CONTOUR_PIXELS: u32 = 0x3fff_ffff;
    if pixels > MAX_CONTOUR_PIXELS {
        return Err(ObjectThresholdError::ContourIndexLimit {
            pixels,
            maximum_pixels: MAX_CONTOUR_PIXELS,
        });
    }
    let edge_slots = pixels
        .checked_mul(4)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let active_count =
        u32::try_from(active_slots.len()).map_err(|_| ObjectThresholdError::InvalidRange)?;
    if active_slots.iter().any(|&slot| slot >= edge_slots)
        || active_slots.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(ObjectThresholdError::InvalidRange);
    }
    let fixed_byte_len = u64::from(edge_slots)
        .checked_mul(8)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let compact_byte_len = u64::from(active_count)
        .checked_mul(12)
        .and_then(|bytes| bytes.checked_add(20))
        .ok_or(ObjectThresholdError::InvalidRange)?;
    if compact_byte_len >= fixed_byte_len {
        return Err(ObjectThresholdError::InvalidRange);
    }
    let output = graph.create_buffer(BufferDesc::new(
        compact_byte_len,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
    ))?;
    if active_count == 0 {
        let mut header = Vec::with_capacity(20);
        for word in [
            COMPACT_CONTOUR_MAGIC,
            COMPACT_CONTOUR_VERSION,
            0,
            0,
            u32::MAX,
        ] {
            header.extend_from_slice(&word.to_ne_bytes());
        }
        graph.add_buffer_upload(output, header)?;
        return Ok(GpuObjectContourEdges {
            buffer: output,
            byte_len: compact_byte_len,
            width,
            height,
            label_buffer: Some(labels),
        });
    }

    let slot_bytes = u64::from(active_count)
        .checked_mul(4)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let slots = graph.create_buffer(BufferDesc::new(
        slot_bytes,
        BufferUsage::STORAGE | BufferUsage::COPY_DST,
    ))?;
    graph.add_buffer_upload(
        slots,
        active_slots
            .iter()
            .flat_map(|slot| slot.to_ne_bytes())
            .collect(),
    )?;
    let field_byte_len = slot_bytes;
    let successor_a = graph.create_buffer(BufferDesc::new(field_byte_len, BufferUsage::STORAGE))?;
    let successor_b = graph.create_buffer(BufferDesc::new(field_byte_len, BufferUsage::STORAGE))?;
    let cycle_a = graph.create_buffer(BufferDesc::new(field_byte_len, BufferUsage::STORAGE))?;
    let cycle_b = graph.create_buffer(BufferDesc::new(field_byte_len, BufferUsage::STORAGE))?;
    let rank_a = graph.create_buffer(BufferDesc::new(field_byte_len, BufferUsage::STORAGE))?;
    let rank_b = graph.create_buffer(BufferDesc::new(field_byte_len, BufferUsage::STORAGE))?;
    let count_buffer =
        graph.create_buffer(BufferDesc::new(field_byte_len, BufferUsage::STORAGE))?;
    let parameters = [width, height, active_count, 0]
        .into_iter()
        .flat_map(u32::to_ne_bytes)
        .collect::<Vec<_>>();

    let link = ShaderId::new("motionforge.object_cell_edges.sparse_link");
    graph.register_wgsl(
        link.clone(),
        include_str!("shaders/object_cell_edges_sparse_link.wgsl"),
    )?;
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "link sparse object label contour edges".into(),
        shader: link,
        reads: vec![],
        writes: vec![],
        buffer_bindings: vec![
            BufferBinding::storage(0, labels, Access::Read),
            BufferBinding::storage(1, slots, Access::Read),
            BufferBinding::storage(2, successor_a, Access::Write),
        ],
        buffer_reads: vec![labels, slots],
        buffer_writes: vec![successor_a],
        workgroups: [active_count.div_ceil(256), 1, 1],
        parameters: parameters.clone(),
    })?;

    let cycle_init = ShaderId::new("motionforge.object_cell_edges.sparse_cycle_init");
    graph.register_wgsl(
        cycle_init.clone(),
        include_str!("shaders/object_cell_edges_sparse_cycle_init.wgsl"),
    )?;
    graph.add_buffer_compute_pass(BufferComputePass {
        label: "initialize sparse contour cycles".into(),
        shader: cycle_init,
        reads: vec![successor_a],
        writes: vec![cycle_a],
        bindings: vec![
            BufferBinding::storage(0, successor_a, Access::Read),
            BufferBinding::storage(1, cycle_a, Access::Write),
        ],
        workgroups: [active_count.div_ceil(256), 1, 1],
        parameters: vec![],
    })?;

    let accumulators_init = ShaderId::new("motionforge.object_cell_edges.compact_init");
    graph.register_wgsl(
        accumulators_init.clone(),
        include_str!("shaders/object_cell_edges_compact_init.wgsl"),
    )?;
    graph.add_buffer_compute_pass(BufferComputePass {
        label: "initialize sparse contour counts and output".into(),
        shader: accumulators_init,
        reads: vec![],
        writes: vec![count_buffer, output],
        bindings: vec![
            BufferBinding::storage(0, count_buffer, Access::Write),
            BufferBinding::storage(1, output, Access::Write),
        ],
        workgroups: [active_count.div_ceil(256), 1, 1],
        parameters: vec![],
    })?;

    let cycle_jump = ShaderId::new("motionforge.object_cell_edges.cycle_jump");
    graph.register_wgsl(
        cycle_jump.clone(),
        include_str!("shaders/object_cell_edges_cycle_jump.wgsl"),
    )?;
    let rounds = (u32::BITS - active_count.saturating_sub(1).leading_zeros()).max(1);
    let mut current_successors = successor_a;
    let mut spare_successors = successor_b;
    let mut current_cycles = cycle_a;
    let mut spare_cycles = cycle_b;
    for round in 0..rounds {
        graph.add_buffer_compute_pass(BufferComputePass {
            label: format!("sparse object contour cycle ranking {round}"),
            shader: cycle_jump.clone(),
            reads: vec![current_successors, current_cycles],
            writes: vec![spare_successors, spare_cycles],
            bindings: vec![
                BufferBinding::storage(0, current_successors, Access::Read),
                BufferBinding::storage(1, current_cycles, Access::Read),
                BufferBinding::storage(2, spare_successors, Access::Write),
                BufferBinding::storage(3, spare_cycles, Access::Write),
            ],
            workgroups: [active_count.div_ceil(256), 1, 1],
            parameters: vec![],
        })?;
        std::mem::swap(&mut current_successors, &mut spare_successors);
        std::mem::swap(&mut current_cycles, &mut spare_cycles);
    }

    let counts_shader = ShaderId::new("motionforge.object_cell_edges.accumulate_counts");
    graph.register_wgsl(
        counts_shader.clone(),
        include_str!("shaders/object_cell_edges_accumulate_counts.wgsl"),
    )?;
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "count sparse contour cycle lengths".into(),
        shader: counts_shader,
        reads: vec![],
        writes: vec![],
        buffer_bindings: vec![
            BufferBinding::storage(0, current_successors, Access::Read),
            BufferBinding::storage(1, current_cycles, Access::Read),
            BufferBinding::storage(2, count_buffer, Access::ReadWrite),
        ],
        buffer_reads: vec![current_successors, current_cycles, count_buffer],
        buffer_writes: vec![count_buffer],
        workgroups: [active_count.div_ceil(256), 1, 1],
        parameters: vec![],
    })?;

    let sparse_rank_init = ShaderId::new("motionforge.object_cell_edges.sparse_rank_init");
    graph.register_wgsl(
        sparse_rank_init.clone(),
        include_str!("shaders/object_cell_edges_sparse_rank_init.wgsl"),
    )?;
    let mut rank_successors = spare_successors;
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "initialize sparse contour order ranks".into(),
        shader: sparse_rank_init,
        reads: vec![],
        writes: vec![],
        buffer_bindings: vec![
            BufferBinding::storage(0, labels, Access::Read),
            BufferBinding::storage(1, slots, Access::Read),
            BufferBinding::storage(2, current_successors, Access::Read),
            BufferBinding::storage(3, current_cycles, Access::Read),
            BufferBinding::storage(4, rank_successors, Access::Write),
            BufferBinding::storage(5, rank_a, Access::Write),
        ],
        buffer_reads: vec![labels, slots, current_successors, current_cycles],
        buffer_writes: vec![rank_successors, rank_a],
        workgroups: [active_count.div_ceil(256), 1, 1],
        parameters: parameters.clone(),
    })?;

    let rank_jump = ShaderId::new("motionforge.object_cell_edges.rank_jump");
    graph.register_wgsl(
        rank_jump.clone(),
        include_str!("shaders/object_cell_edges_rank_jump.wgsl"),
    )?;
    let mut rank_successor_spare = current_successors;
    let mut current_ranks = rank_a;
    let mut spare_ranks = rank_b;
    for round in 0..rounds {
        graph.add_buffer_compute_pass(BufferComputePass {
            label: format!("sparse object contour order {round}"),
            shader: rank_jump.clone(),
            reads: vec![rank_successors, current_ranks],
            writes: vec![rank_successor_spare, spare_ranks],
            bindings: vec![
                BufferBinding::storage(0, rank_successors, Access::Read),
                BufferBinding::storage(1, current_ranks, Access::Read),
                BufferBinding::storage(2, rank_successor_spare, Access::Write),
                BufferBinding::storage(3, spare_ranks, Access::Write),
            ],
            workgroups: [active_count.div_ceil(256), 1, 1],
            parameters: vec![],
        })?;
        std::mem::swap(&mut rank_successors, &mut rank_successor_spare);
        std::mem::swap(&mut current_ranks, &mut spare_ranks);
    }

    let normalize = ShaderId::new("motionforge.object_cell_edges.rank_normalize");
    graph.register_wgsl(
        normalize.clone(),
        include_str!("shaders/object_cell_edges_rank_normalize.wgsl"),
    )?;
    graph.add_buffer_compute_pass(BufferComputePass {
        label: "normalize sparse contour cycle order".into(),
        shader: normalize,
        reads: vec![rank_successors, current_cycles, count_buffer, current_ranks],
        writes: vec![spare_ranks],
        bindings: vec![
            BufferBinding::storage(0, rank_successors, Access::Read),
            BufferBinding::storage(1, current_cycles, Access::Read),
            BufferBinding::storage(2, count_buffer, Access::Read),
            BufferBinding::storage(3, current_ranks, Access::Read),
            BufferBinding::storage(4, spare_ranks, Access::Write),
        ],
        workgroups: [active_count.div_ceil(256), 1, 1],
        parameters: vec![],
    })?;

    let sparse_compact = ShaderId::new("motionforge.object_cell_edges.sparse_compact");
    graph.register_wgsl(
        sparse_compact.clone(),
        include_str!("shaders/object_cell_edges_sparse_compact.wgsl"),
    )?;
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "emit sparse ordered contour corners".into(),
        shader: sparse_compact,
        reads: vec![],
        writes: vec![],
        buffer_bindings: vec![
            BufferBinding::storage(0, slots, Access::Read),
            BufferBinding::storage(1, rank_successors, Access::Read),
            BufferBinding::storage(2, current_cycles, Access::Read),
            BufferBinding::storage(3, spare_ranks, Access::Read),
            BufferBinding::storage(4, count_buffer, Access::Read),
            BufferBinding::storage(5, output, Access::ReadWrite),
        ],
        buffer_reads: vec![
            slots,
            rank_successors,
            current_cycles,
            spare_ranks,
            count_buffer,
            output,
        ],
        buffer_writes: vec![output],
        workgroups: [active_count.div_ceil(256), 1, 1],
        parameters,
    })?;

    Ok(GpuObjectContourEdges {
        buffer: output,
        byte_len: compact_byte_len,
        width,
        height,
        label_buffer: Some(labels),
    })
}

fn validate_object_label_buffer(
    graph: &RenderGraph,
    labels: BufferId,
    pixels: u32,
) -> Result<(), ObjectThresholdError> {
    let label_desc = graph
        .buffer_desc(labels)
        .ok_or(GraphError::UnknownBuffer { buffer: labels })?;
    if label_desc.size != (u64::from(pixels) + 1) * 4
        || !label_desc
            .usage
            .contains(BufferUsage::STORAGE | BufferUsage::COPY_SRC)
    {
        return Err(ObjectThresholdError::InvalidRange);
    }
    Ok(())
}

fn add_object_contour_edges_impl(
    graph: &mut RenderGraph,
    input: Option<TextureId>,
    width: u32,
    height: u32,
    label_buffer: Option<BufferId>,
    labels_only: bool,
    compact_capacity: Option<u32>,
) -> Result<GpuObjectContourEdges, ObjectThresholdError> {
    let pixels = width
        .checked_mul(height)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    if pixels == 0 {
        return Err(ObjectThresholdError::InvalidRange);
    }
    // Four edge slots per pixel must stay below the reserved cycle-ID sentinels.
    const MAX_CONTOUR_PIXELS: u32 = 0x3fff_ffff;
    if pixels > MAX_CONTOUR_PIXELS {
        return Err(ObjectThresholdError::ContourIndexLimit {
            pixels,
            maximum_pixels: MAX_CONTOUR_PIXELS,
        });
    }
    let edge_count = pixels
        .checked_mul(4)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let field_byte_len = u64::from(edge_count)
        .checked_mul(4)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let fixed_byte_len = u64::from(edge_count)
        .checked_mul(8)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let byte_len = match compact_capacity {
        Some(maximum_active_edges) => u64::from(maximum_active_edges)
            .checked_mul(12)
            .and_then(|bytes| bytes.checked_add(20))
            .ok_or(ObjectThresholdError::InvalidRange)?,
        None => fixed_byte_len,
    };
    if compact_capacity.is_some() && byte_len >= fixed_byte_len {
        return Err(ObjectThresholdError::InvalidRange);
    }
    let field_usage = BufferUsage::STORAGE;
    let successor_a = graph.create_buffer(BufferDesc::new(field_byte_len, field_usage))?;
    let successor_b = graph.create_buffer(BufferDesc::new(field_byte_len, field_usage))?;
    let cycle_a = graph.create_buffer(BufferDesc::new(field_byte_len, field_usage))?;
    let cycle_b = graph.create_buffer(BufferDesc::new(field_byte_len, field_usage))?;
    let rank_b = graph.create_buffer(BufferDesc::new(field_byte_len, field_usage))?;
    let count_buffer =
        graph.create_buffer(BufferDesc::new(field_byte_len, BufferUsage::STORAGE))?;
    let output = graph.create_buffer(BufferDesc::new(
        byte_len,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC,
    ))?;
    if labels_only != (input.is_none() && label_buffer.is_some()) {
        return Err(ObjectThresholdError::InvalidRange);
    }
    let parameters = [width, height, edge_count, 0]
        .into_iter()
        .flat_map(u32::to_ne_bytes)
        .collect::<Vec<_>>();

    let emit_name = if labels_only {
        "motionforge.object_cell_edges.emit_labels"
    } else if label_buffer.is_some() {
        "motionforge.object_cell_edges.emit_labeled"
    } else {
        "motionforge.object_cell_edges.emit"
    };
    let emit = ShaderId::new(emit_name);
    graph.register_wgsl(
        emit.clone(),
        if labels_only {
            include_str!("shaders/object_cell_label_only_edges_emit.wgsl")
        } else if label_buffer.is_some() {
            include_str!("shaders/object_cell_label_edges_emit.wgsl")
        } else {
            include_str!("shaders/object_cell_edges_emit.wgsl")
        },
    )?;
    let mut emit_bindings = Vec::new();
    let mut emit_reads = Vec::new();
    let emit_input = if labels_only {
        let labels = label_buffer.ok_or(ObjectThresholdError::InvalidRange)?;
        emit_bindings.extend([
            BufferBinding::storage(0, labels, Access::Read),
            BufferBinding::storage(1, successor_a, Access::Write),
            BufferBinding::storage(2, cycle_a, Access::Write),
        ]);
        emit_reads.push(labels);
        None
    } else if let Some(labels) = label_buffer {
        emit_bindings.push(BufferBinding::storage(1, labels, Access::Read));
        emit_reads.push(labels);
        emit_bindings.push(BufferBinding::storage(2, successor_a, Access::Write));
        emit_bindings.push(BufferBinding::storage(3, cycle_a, Access::Write));
        input
    } else {
        emit_bindings.push(BufferBinding::storage(1, successor_a, Access::Write));
        emit_bindings.push(BufferBinding::storage(2, cycle_a, Access::Write));
        input
    };
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "emit object cell edges".into(),
        shader: emit,
        reads: emit_input.into_iter().collect(),
        writes: vec![],
        buffer_bindings: emit_bindings,
        buffer_reads: emit_reads,
        buffer_writes: vec![successor_a, cycle_a],
        workgroups: [width.div_ceil(16), height.div_ceil(16), 1],
        parameters: parameters.clone(),
    })?;

    let link_name = if labels_only {
        "motionforge.object_cell_edges.link_labels"
    } else if label_buffer.is_some() {
        "motionforge.object_cell_edges.link_labeled"
    } else {
        "motionforge.object_cell_edges.link"
    };
    let link = ShaderId::new(link_name);
    graph.register_wgsl(
        link.clone(),
        if label_buffer.is_some() {
            include_str!("shaders/object_cell_label_edges_link.wgsl")
        } else {
            include_str!("shaders/object_cell_edges_link.wgsl")
        },
    )?;
    let mut link_bindings = Vec::new();
    let mut link_reads = vec![successor_a];
    let (link_input, link_source_binding) = if labels_only {
        let labels = label_buffer.ok_or(ObjectThresholdError::InvalidRange)?;
        link_bindings.push(BufferBinding::storage(0, labels, Access::Read));
        link_reads.push(labels);
        (None, 1)
    } else if let Some(labels) = label_buffer {
        link_bindings.push(BufferBinding::storage(0, labels, Access::Read));
        link_reads.push(labels);
        (None, 1)
    } else {
        (input, 1)
    };
    link_bindings.extend([
        BufferBinding::storage(link_source_binding, successor_a, Access::Read),
        BufferBinding::storage(link_source_binding + 1, successor_b, Access::Write),
    ]);
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "link object cell edges".into(),
        shader: link,
        reads: link_input.into_iter().collect(),
        writes: vec![],
        buffer_bindings: link_bindings,
        buffer_reads: link_reads,
        buffer_writes: vec![successor_b],
        workgroups: [edge_count.div_ceil(256), 1, 1],
        parameters: parameters.clone(),
    })?;
    let mut current_successors = successor_b;
    let mut spare_successors = successor_a;
    let mut current_cycles = cycle_a;
    let mut spare_cycles = cycle_b;
    let rounds = (u32::BITS - edge_count.saturating_sub(1).leading_zeros()).max(1);

    let cycle_jump = ShaderId::new("motionforge.object_cell_edges.cycle_jump");
    graph.register_wgsl(
        cycle_jump.clone(),
        include_str!("shaders/object_cell_edges_cycle_jump.wgsl"),
    )?;
    for round in 0..rounds {
        graph.add_buffer_compute_pass(BufferComputePass {
            label: format!("object contour cycle ranking {round}"),
            shader: cycle_jump.clone(),
            reads: vec![current_successors, current_cycles],
            writes: vec![spare_successors, spare_cycles],
            bindings: vec![
                BufferBinding::storage(0, current_successors, Access::Read),
                BufferBinding::storage(1, current_cycles, Access::Read),
                BufferBinding::storage(2, spare_successors, Access::Write),
                BufferBinding::storage(3, spare_cycles, Access::Write),
            ],
            workgroups: [edge_count.div_ceil(256), 1, 1],
            parameters: vec![],
        })?;
        std::mem::swap(&mut current_successors, &mut spare_successors);
        std::mem::swap(&mut current_cycles, &mut spare_cycles);
    }

    let accumulators_init = ShaderId::new(if compact_capacity.is_some() {
        "motionforge.object_cell_edges.compact_init"
    } else {
        "motionforge.object_cell_edges.accumulators_init"
    });
    graph.register_wgsl(
        accumulators_init.clone(),
        if compact_capacity.is_some() {
            include_str!("shaders/object_cell_edges_compact_init.wgsl")
        } else {
            include_str!("shaders/object_cell_edges_accumulators_init.wgsl")
        },
    )?;
    if compact_capacity.is_some() {
        graph.add_buffer_compute_pass(BufferComputePass {
            label: "initialize compact contour records".into(),
            shader: accumulators_init,
            reads: vec![],
            writes: vec![count_buffer, output],
            bindings: vec![
                BufferBinding::storage(0, count_buffer, Access::Write),
                BufferBinding::storage(1, output, Access::Write),
            ],
            workgroups: [edge_count.div_ceil(256), 1, 1],
            parameters: vec![],
        })?;
    } else {
        graph.add_buffer_compute_pass(BufferComputePass {
            label: "initialize contour cycle measurements".into(),
            shader: accumulators_init,
            reads: vec![],
            writes: vec![count_buffer],
            bindings: vec![BufferBinding::storage(0, count_buffer, Access::Write)],
            workgroups: [edge_count.div_ceil(256), 1, 1],
            parameters: vec![],
        })?;
    }

    let counts_shader = ShaderId::new("motionforge.object_cell_edges.accumulate_counts");
    graph.register_wgsl(
        counts_shader.clone(),
        include_str!("shaders/object_cell_edges_accumulate_counts.wgsl"),
    )?;
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "count contour cycle edges".into(),
        shader: counts_shader,
        reads: vec![],
        writes: vec![],
        buffer_bindings: vec![
            BufferBinding::storage(0, current_successors, Access::Read),
            BufferBinding::storage(1, current_cycles, Access::Read),
            BufferBinding::storage(2, count_buffer, Access::ReadWrite),
        ],
        buffer_reads: vec![current_successors, current_cycles, count_buffer],
        buffer_writes: vec![count_buffer],
        workgroups: [edge_count.div_ceil(256), 1, 1],
        parameters: vec![],
    })?;

    let rank_init = ShaderId::new("motionforge.object_cell_edges.rank_init");
    graph.register_wgsl(
        rank_init.clone(),
        include_str!("shaders/object_cell_edges_rank_init.wgsl"),
    )?;
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "initialize object contour edge ranks".into(),
        shader: rank_init,
        reads: vec![],
        writes: vec![],
        buffer_bindings: vec![
            BufferBinding::storage(0, current_successors, Access::Read),
            BufferBinding::storage(1, current_cycles, Access::Read),
            BufferBinding::storage(2, spare_successors, Access::Write),
            BufferBinding::storage(3, spare_cycles, Access::Write),
        ],
        buffer_reads: vec![current_successors, current_cycles],
        buffer_writes: vec![spare_successors, spare_cycles],
        workgroups: [edge_count.div_ceil(256), 1, 1],
        parameters: parameters.clone(),
    })?;
    std::mem::swap(&mut current_successors, &mut spare_successors);
    let mut current_ranks = spare_cycles;
    let mut spare_ranks = rank_b;

    let rank_jump = ShaderId::new("motionforge.object_cell_edges.rank_jump");
    graph.register_wgsl(
        rank_jump.clone(),
        include_str!("shaders/object_cell_edges_rank_jump.wgsl"),
    )?;
    for round in 0..rounds {
        graph.add_buffer_compute_pass(BufferComputePass {
            label: format!("object contour edge order {round}"),
            shader: rank_jump.clone(),
            reads: vec![current_successors, current_ranks],
            writes: vec![spare_successors, spare_ranks],
            bindings: vec![
                BufferBinding::storage(0, current_successors, Access::Read),
                BufferBinding::storage(1, current_ranks, Access::Read),
                BufferBinding::storage(2, spare_successors, Access::Write),
                BufferBinding::storage(3, spare_ranks, Access::Write),
            ],
            workgroups: [edge_count.div_ceil(256), 1, 1],
            parameters: vec![],
        })?;
        std::mem::swap(&mut current_successors, &mut spare_successors);
        std::mem::swap(&mut current_ranks, &mut spare_ranks);
    }
    let normalize = ShaderId::new("motionforge.object_cell_edges.rank_normalize");
    graph.register_wgsl(
        normalize.clone(),
        include_str!("shaders/object_cell_edges_rank_normalize.wgsl"),
    )?;
    graph.add_buffer_compute_pass(BufferComputePass {
        label: "normalize contour cycle order".into(),
        shader: normalize,
        reads: vec![
            current_successors,
            current_cycles,
            count_buffer,
            current_ranks,
        ],
        writes: vec![spare_ranks],
        bindings: vec![
            BufferBinding::storage(0, current_successors, Access::Read),
            BufferBinding::storage(1, current_cycles, Access::Read),
            BufferBinding::storage(2, count_buffer, Access::Read),
            BufferBinding::storage(3, current_ranks, Access::Read),
            BufferBinding::storage(4, spare_ranks, Access::Write),
        ],
        workgroups: [edge_count.div_ceil(256), 1, 1],
        parameters: vec![],
    })?;
    let compact = ShaderId::new(if compact_capacity.is_some() {
        "motionforge.object_cell_edges.compact_atomic"
    } else {
        "motionforge.object_cell_edges.compact"
    });
    graph.register_wgsl(
        compact.clone(),
        if compact_capacity.is_some() {
            include_str!("shaders/object_cell_edges_compact_atomic.wgsl")
        } else {
            include_str!("shaders/object_cell_edges_compact.wgsl")
        },
    )?;
    if compact_capacity.is_some() {
        graph.add_mixed_compute_pass(MixedComputePass {
            label: "append compact ordered contour corners".into(),
            shader: compact,
            reads: vec![],
            writes: vec![],
            buffer_bindings: vec![
                BufferBinding::storage(0, current_successors, Access::Read),
                BufferBinding::storage(1, current_cycles, Access::Read),
                BufferBinding::storage(2, spare_ranks, Access::Read),
                BufferBinding::storage(3, count_buffer, Access::Read),
                BufferBinding::storage(4, output, Access::ReadWrite),
            ],
            buffer_reads: vec![
                current_successors,
                current_cycles,
                spare_ranks,
                count_buffer,
                output,
            ],
            buffer_writes: vec![output],
            workgroups: [edge_count.div_ceil(256), 1, 1],
            parameters: parameters.clone(),
        })?;
    } else {
        graph.add_mixed_compute_pass(MixedComputePass {
            label: "emit ordered contour corners".into(),
            shader: compact,
            reads: vec![],
            writes: vec![],
            buffer_bindings: vec![
                BufferBinding::storage(0, current_successors, Access::Read),
                BufferBinding::storage(1, current_cycles, Access::Read),
                BufferBinding::storage(2, spare_ranks, Access::Read),
                BufferBinding::storage(3, count_buffer, Access::Read),
                BufferBinding::storage(4, output, Access::Write),
            ],
            buffer_reads: vec![
                current_successors,
                current_cycles,
                spare_ranks,
                count_buffer,
            ],
            buffer_writes: vec![output],
            workgroups: [edge_count.div_ceil(256), 1, 1],
            parameters: parameters.clone(),
        })?;
    }
    Ok(GpuObjectContourEdges {
        buffer: output,
        byte_len,
        width,
        height,
        label_buffer,
    })
}
