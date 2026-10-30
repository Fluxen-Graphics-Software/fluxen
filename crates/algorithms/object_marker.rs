//! Graph-native color selection for object segmentation.
use motionforge_core::{
    BufferDesc, BufferUsage, PixelFormat, ResourceDimension, TextureDesc, TextureUsage,
};
use motionforge_gpu::{
    Access, BufferBinding, BufferComputePass, BufferId, ComputePass, GraphError, MixedComputePass,
    RenderGraph, ShaderId, TextureId,
};
use std::collections::BTreeMap;

const MAX_OBJECT_DISTANCE_STORAGE_BUFFER_BYTES: u64 = 128 * 1024 * 1024;

/// Inclusive HSL selection ranges. Hue is in degrees; saturation and lightness are normalized.
/// A hue range whose start exceeds its end wraps around zero. Output is an opaque binary RGBA8 mask.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HslThreshold {
    hue: [f32; 2],
    saturation: [f32; 2],
    lightness: [f32; 2],
}

/// Maximum number of iterative component or watershed graph passes.
pub const MAX_OBJECT_GRAPH_ITERATIONS: u32 = 4096;

/// Invalid threshold parameters or graph resources.
#[derive(Debug)]
pub enum ObjectThresholdError {
    /// Ranges must be finite and within their domains; saturation and lightness must be ordered.
    InvalidRange,
    /// Iteration count must be positive and within the graph budget limit.
    InvalidIterationBudget { iterations: u32, maximum: u32 },
    /// The scalable GPU contour edge buffers cannot process this many pixels.
    ContourExtentTooLarge { pixels: u32, maximum: u32 },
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
            Self::ContourExtentTooLarge { pixels, maximum } => {
                write!(f, "contour extent {pixels} exceeds maximum {maximum}")
            }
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
/// neighborhood. Values below 0.5 and points outside the foreground are discarded. The result
/// is an opaque RGBA8 peak mask; it is not yet a component-labelled marker image. A small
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
#[doc(hidden)]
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
) -> Result<motionforge_gpu::BufferId, ObjectThresholdError> {
    add_object_components_with_connectivity(graph, mask, iterations, 8, false)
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
) -> Result<motionforge_gpu::BufferId, ObjectThresholdError> {
    add_object_components_with_connectivity(graph, mask, max_rounds, 8, true)
}

fn add_object_components_with_connectivity(
    graph: &mut RenderGraph,
    mask: TextureId,
    iterations: u32,
    connectivity: u32,
    pointer_jump: bool,
) -> Result<motionforge_gpu::BufferId, ObjectThresholdError> {
    use motionforge_core::{BufferDesc, BufferUsage};
    use motionforge_gpu::{Access, BufferBinding, BufferComputePass, MixedComputePass};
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
    graph.add_buffer_compute_pass(BufferComputePass {
        label: "check object component convergence".into(),
        shader: check,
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
    graph.add_buffer_compute_pass(BufferComputePass {
        label: "reduce object component convergence flags".into(),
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
    components: motionforge_gpu::BufferId,
) -> Result<TextureId, ObjectThresholdError> {
    use motionforge_core::{BufferDesc, BufferUsage};
    use motionforge_gpu::{Access, BufferBinding, BufferComputePass, MixedComputePass};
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
        workgroups: [(count - 1).div_ceil(64), 1, 1],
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
    markers: motionforge_gpu::BufferId,
    components: motionforge_gpu::BufferId,
    iterations: u32,
) -> Result<motionforge_gpu::BufferId, ObjectThresholdError> {
    add_object_watershed_internal(graph, foreground, markers, components, iterations, false)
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
    markers: motionforge_gpu::BufferId,
    components: motionforge_gpu::BufferId,
    chunk_iterations: u32,
) -> Result<motionforge_gpu::BufferId, ObjectThresholdError> {
    add_object_watershed_internal(
        graph,
        foreground,
        markers,
        components,
        chunk_iterations,
        true,
    )
}

fn add_object_watershed_internal(
    graph: &mut RenderGraph,
    foreground: TextureId,
    markers: motionforge_gpu::BufferId,
    components: motionforge_gpu::BufferId,
    iterations: u32,
    runtime_convergence: bool,
) -> Result<motionforge_gpu::BufferId, ObjectThresholdError> {
    use motionforge_core::{BufferDesc, BufferUsage};
    use motionforge_gpu::{Access, BufferBinding, BufferComputePass, MixedComputePass};
    if !(1..=MAX_OBJECT_GRAPH_ITERATIONS).contains(&iterations) {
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
    let propagate = ShaderId::new("motionforge.object_watershed_propagate");
    graph.register_wgsl(
        propagate.clone(),
        include_str!("shaders/object_watershed_propagate.wgsl"),
    )?;
    let add_round = |graph: &mut RenderGraph,
                     current: motionforge_gpu::BufferId,
                     previous: motionforge_gpu::BufferId,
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
    for iteration in 0..iterations {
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
    for iteration in 0..rounds_per_chunk {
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
        graph.register_runtime_repeat_region(motionforge_gpu::RuntimeRepeatRegion {
            initial_passes: initial_status_passes.to_vec(),
            passes: repeat_passes,
            condition_buffer: output,
            condition_offset: pixel_count * 4,
            rounds_per_chunk,
            chunks_per_submission: 4,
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
) -> Result<[motionforge_gpu::PassId; 2], ObjectThresholdError> {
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
) -> Result<(TextureId, motionforge_gpu::BufferId), ObjectThresholdError> {
    use motionforge_core::{BufferDesc, BufferUsage};
    use motionforge_gpu::{Access, BufferBinding, BufferComputePass, MixedComputePass};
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
    let labels = add_object_components_with_connectivity(graph, inverted, iterations, 4, false)?;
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
/// The readback contains two `u32` words per pixel-side slot in row-major order:
/// `(cycle_id, active_and_rank)`. The high rank bit marks an active corner; inactive slots use zero
/// and nonzero low-bit values encode pipeline errors. Each foreground pixel contributes at most
/// four directed cell edges. The GPU computes cycle identity, rank, and corner compaction; host
/// code groups records by cycle and rank, then computes exact signed area from integer corners.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuObjectContourEdges {
    /// Storage buffer containing a packed two-word record per possible pixel-side edge.
    pub buffer: BufferId,
    /// Number of bytes to read back from the edge record buffer.
    pub byte_len: u64,
    /// Input image width.
    pub width: u32,
    /// Input image height.
    pub height: u32,
    /// Optional source watershed labels used to separate edge cycles by label.
    pub label_buffer: Option<BufferId>,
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
    WordCount { expected: usize, actual: usize },
    /// GPU marked a pipeline stage as non-converged or invalid.
    InvalidEdgeState { slot: usize, state: u32 },
    /// A ring record had inconsistent area or repeated ordering rank.
    InvalidRing { cycle_id: u32 },
    /// Per-label decoding requires the label buffer to be included in the same readback batch.
    MissingLabels,
    /// A label buffer was supplied to a binary-mask result.
    UnexpectedLabels,
    /// Label readback size did not match image dimensions plus the status word.
    LabelWordCount { expected: usize, actual: usize },
    /// Watershed label status was nonzero.
    InvalidLabelStatus { status: u32 },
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
    /// Groups and materializes final GPU-ranked edge records into ordered contour rings.
    ///
    /// This performs output serialization only: cycle IDs, corner selection, area, and order
    /// come from GPU-computed records. A non-success edge state rejects the entire readback.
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
        let expected = usize::try_from(self.byte_len / 4).unwrap_or(usize::MAX);
        if words.len() != expected {
            return Err(GpuContourDecodeError::WordCount {
                expected,
                actual: words.len(),
            });
        }
        let pixel_count = self.width as usize * self.height as usize;
        let expected_words = pixel_count.saturating_mul(8);
        if words.len() != expected_words {
            return Err(GpuContourDecodeError::WordCount {
                expected: expected_words,
                actual: words.len(),
            });
        }
        let mut rings = BTreeMap::<u32, Vec<(u32, GpuContourPoint, Option<u32>)>>::new();
        for (slot, record) in words.as_chunks::<2>().0.iter().enumerate() {
            if record[1] == 0 {
                continue;
            }
            if record[1] & 0x8000_0000 == 0 {
                return Err(GpuContourDecodeError::InvalidEdgeState {
                    slot,
                    state: record[1],
                });
            }
            if slot >= pixel_count * 4 {
                return Err(GpuContourDecodeError::WordCount {
                    expected: expected_words,
                    actual: words.len(),
                });
            }
            let pixel = slot / 4;
            let x = (pixel % self.width as usize) as u32;
            let y = (pixel / self.width as usize) as u32;
            let point = match slot % 4 {
                0 => GpuContourPoint { x, y },
                1 => GpuContourPoint { x: x + 1, y },
                2 => GpuContourPoint { x: x + 1, y: y + 1 },
                _ => GpuContourPoint { x, y: y + 1 },
            };
            let label = labels.map(|labels| labels[pixel]);
            if label.is_some_and(|label| label <= 1 || label == u32::MAX) {
                return Err(GpuContourDecodeError::InvalidRing {
                    cycle_id: record[0],
                });
            }
            rings
                .entry(record[0])
                .or_default()
                .push((record[1] & 0x7fff_ffff, point, label));
        }
        let mut output = Vec::with_capacity(rings.len());
        for (cycle_id, mut records) in rings {
            records.sort_by_key(|(rank, _, _)| *rank);
            let Some((_, _, label)) = records.first().copied() else {
                continue;
            };
            if records
                .iter()
                .enumerate()
                .any(|(index, (rank, _, edge_label))| {
                    *edge_label != label || (index > 0 && *rank == records[index - 1].0)
                })
            {
                return Err(GpuContourDecodeError::InvalidRing { cycle_id });
            }
            let vertices = records
                .into_iter()
                .map(|(_, point, _)| point)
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
        }
        Ok(output)
    }
}

/// Maximum pixel count for four 16-byte intermediate edge records to fit a 128 MiB storage binding.
/// Maximum image pixels supported by the GPU contour graph's bounded scratch buffers.
pub const MAX_GPU_OBJECT_CONTOUR_EDGE_PIXELS: u32 = 2_796_202;

/// Declares parallel edge emission and cycle ordering for a binary RGBA8 image.
///
/// Foreground pixels are represented as closed pixel-cell boundaries. At diagonal saddles, the
/// successor rule keeps each foreground cell's boundary on its own ring. Fixed ping-pong passes
/// compute cycle IDs and distances to each canonical edge without host synchronization. The
/// result is a sparse set of active records in a fixed-capacity buffer; consumers must ignore
/// inactive slots. The final readback may be grouped and sorted on the host, but geometry and
/// edge order are computed on the GPU.
pub fn add_object_contour_edges_to_graph(
    graph: &mut RenderGraph,
    input: TextureId,
) -> Result<GpuObjectContourEdges, ObjectThresholdError> {
    add_object_contour_edges_impl(graph, input, None)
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
    add_object_contour_edges_impl(graph, image, Some(labels))
}

fn add_object_contour_edges_impl(
    graph: &mut RenderGraph,
    input: TextureId,
    label_buffer: Option<BufferId>,
) -> Result<GpuObjectContourEdges, ObjectThresholdError> {
    let desc = graph
        .texture_desc(input)
        .ok_or(GraphError::UnknownTexture { texture: input })?;
    if desc.dimension != ResourceDimension::D2 || desc.format != PixelFormat::Rgba8 {
        return Err(ObjectThresholdError::UnsupportedInput);
    }
    let pixels = desc
        .extent
        .width
        .checked_mul(desc.extent.height)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    if pixels == 0 || pixels > MAX_GPU_OBJECT_CONTOUR_EDGE_PIXELS {
        return Err(ObjectThresholdError::ContourExtentTooLarge {
            pixels,
            maximum: MAX_GPU_OBJECT_CONTOUR_EDGE_PIXELS,
        });
    }
    let edge_count = pixels
        .checked_mul(4)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let intermediate_byte_len = u64::from(edge_count)
        .checked_mul(12)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let byte_len = u64::from(edge_count)
        .checked_mul(8)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let first = graph.create_buffer(BufferDesc::new(
        intermediate_byte_len,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC,
    ))?;
    let second = graph.create_buffer(BufferDesc::new(
        intermediate_byte_len,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC,
    ))?;
    let dimensions = [desc.extent.width, desc.extent.height, edge_count, 0]
        .into_iter()
        .flat_map(u32::to_ne_bytes)
        .collect::<Vec<_>>();

    let emit = ShaderId::new(if label_buffer.is_some() {
        "motionforge.object_cell_edges.emit_labeled"
    } else {
        "motionforge.object_cell_edges.emit"
    });
    graph.register_wgsl(
        emit.clone(),
        if label_buffer.is_some() {
            include_str!("shaders/object_cell_label_edges_emit.wgsl")
        } else {
            include_str!("shaders/object_cell_edges_emit.wgsl")
        },
    )?;
    let mut emit_bindings = Vec::new();
    let mut emit_reads = Vec::new();
    let emit_edge_binding = if let Some(labels) = label_buffer {
        emit_bindings.push(BufferBinding::storage(1, labels, Access::Read));
        emit_reads.push(labels);
        2
    } else {
        1
    };
    emit_bindings.push(BufferBinding::storage(
        emit_edge_binding,
        first,
        Access::Write,
    ));
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "emit object cell edges".into(),
        shader: emit,
        reads: vec![input],
        writes: vec![],
        buffer_bindings: emit_bindings,
        buffer_reads: emit_reads,
        buffer_writes: vec![first],
        workgroups: [
            desc.extent.width.div_ceil(16),
            desc.extent.height.div_ceil(16),
            1,
        ],
        parameters: dimensions.clone(),
    })?;

    let link = ShaderId::new(if label_buffer.is_some() {
        "motionforge.object_cell_edges.link_labeled"
    } else {
        "motionforge.object_cell_edges.link"
    });
    graph.register_wgsl(
        link.clone(),
        if label_buffer.is_some() {
            include_str!("shaders/object_cell_label_edges_link.wgsl")
        } else {
            include_str!("shaders/object_cell_edges_link.wgsl")
        },
    )?;
    let mut link_bindings = Vec::new();
    let mut link_reads = vec![first];
    let mut link_source_binding = 1;
    if let Some(labels) = label_buffer {
        link_bindings.push(BufferBinding::storage(1, labels, Access::Read));
        link_reads.push(labels);
        link_source_binding = 2;
    }
    link_bindings.extend([
        BufferBinding::storage(link_source_binding, first, Access::Read),
        BufferBinding::storage(link_source_binding + 1, second, Access::Write),
    ]);
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "link object cell edges".into(),
        shader: link,
        reads: vec![input],
        writes: vec![],
        buffer_bindings: link_bindings,
        buffer_reads: link_reads,
        buffer_writes: vec![second],
        workgroups: [edge_count.div_ceil(256), 1, 1],
        parameters: dimensions.clone(),
    })?;
    let mut current = second;
    let mut spare = first;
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
            reads: vec![current],
            writes: vec![spare],
            bindings: vec![
                BufferBinding::storage(0, current, Access::Read),
                BufferBinding::storage(1, spare, Access::Write),
            ],
            workgroups: [edge_count.div_ceil(256), 1, 1],
            parameters: vec![],
        })?;
        std::mem::swap(&mut current, &mut spare);
    }

    let count_buffer = graph.create_buffer(BufferDesc::new(
        u64::from(edge_count) * 4,
        BufferUsage::STORAGE,
    ))?;
    let accumulators_init = ShaderId::new("motionforge.object_cell_edges.accumulators_init");
    graph.register_wgsl(
        accumulators_init.clone(),
        include_str!("shaders/object_cell_edges_accumulators_init.wgsl"),
    )?;
    graph.add_buffer_compute_pass(BufferComputePass {
        label: "initialize contour cycle measurements".into(),
        shader: accumulators_init,
        reads: vec![],
        writes: vec![count_buffer],
        bindings: vec![BufferBinding::storage(0, count_buffer, Access::Write)],
        workgroups: [edge_count.div_ceil(256), 1, 1],
        parameters: vec![],
    })?;

    let counts_shader = ShaderId::new("motionforge.object_cell_edges.accumulate_counts");
    graph.register_wgsl(
        counts_shader.clone(),
        include_str!("shaders/object_cell_edges_accumulate_counts.wgsl"),
    )?;
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "count contour cycle edges".into(),
        shader: counts_shader,
        reads: vec![input],
        writes: vec![],
        buffer_bindings: vec![
            BufferBinding::storage(1, current, Access::Read),
            BufferBinding::storage(2, count_buffer, Access::ReadWrite),
        ],
        buffer_reads: vec![current, count_buffer],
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
        reads: vec![input],
        writes: vec![],
        buffer_bindings: vec![
            BufferBinding::storage(1, current, Access::Read),
            BufferBinding::storage(2, spare, Access::Write),
        ],
        buffer_reads: vec![current],
        buffer_writes: vec![spare],
        workgroups: [edge_count.div_ceil(256), 1, 1],
        parameters: dimensions.clone(),
    })?;
    std::mem::swap(&mut current, &mut spare);

    let rank_jump = ShaderId::new("motionforge.object_cell_edges.rank_jump");
    graph.register_wgsl(
        rank_jump.clone(),
        include_str!("shaders/object_cell_edges_rank_jump.wgsl"),
    )?;
    for round in 0..rounds {
        graph.add_buffer_compute_pass(BufferComputePass {
            label: format!("object contour edge order {round}"),
            shader: rank_jump.clone(),
            reads: vec![current],
            writes: vec![spare],
            bindings: vec![
                BufferBinding::storage(0, current, Access::Read),
                BufferBinding::storage(1, spare, Access::Write),
            ],
            workgroups: [edge_count.div_ceil(256), 1, 1],
            parameters: vec![],
        })?;
        std::mem::swap(&mut current, &mut spare);
    }
    let normalize = ShaderId::new("motionforge.object_cell_edges.rank_normalize");
    graph.register_wgsl(
        normalize.clone(),
        include_str!("shaders/object_cell_edges_rank_normalize.wgsl"),
    )?;
    graph.add_buffer_compute_pass(BufferComputePass {
        label: "normalize contour cycle order".into(),
        shader: normalize,
        reads: vec![current, count_buffer],
        writes: vec![spare],
        bindings: vec![
            BufferBinding::storage(0, current, Access::Read),
            BufferBinding::storage(1, count_buffer, Access::Read),
            BufferBinding::storage(2, spare, Access::Write),
        ],
        workgroups: [edge_count.div_ceil(256), 1, 1],
        parameters: vec![],
    })?;
    std::mem::swap(&mut current, &mut spare);
    let compact = ShaderId::new("motionforge.object_cell_edges.compact");
    graph.register_wgsl(
        compact.clone(),
        include_str!("shaders/object_cell_edges_compact.wgsl"),
    )?;
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "emit ordered contour corners".into(),
        shader: compact,
        reads: vec![input],
        writes: vec![],
        buffer_bindings: vec![
            BufferBinding::storage(1, current, Access::Read),
            BufferBinding::storage(2, count_buffer, Access::Read),
            BufferBinding::storage(3, spare, Access::Write),
        ],
        buffer_reads: vec![current, count_buffer],
        buffer_writes: vec![spare],
        workgroups: [edge_count.div_ceil(256), 1, 1],
        parameters: vec![],
    })?;
    Ok(GpuObjectContourEdges {
        buffer: spare,
        byte_len,
        width: desc.extent.width,
        height: desc.extent.height,
        label_buffer,
    })
}
