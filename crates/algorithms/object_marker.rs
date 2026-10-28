//! Graph-native color selection for object segmentation.
use motionforge_core::{
    BufferDesc, BufferUsage, PixelFormat, ResourceDimension, TextureDesc, TextureUsage,
};
use motionforge_gpu::{
    Access, BufferBinding, BufferComputePass, BufferId, ComputePass, GraphError, MixedComputePass,
    RenderGraph, ShaderId, TextureId,
};
use std::collections::BTreeMap;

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

/// Declares a two-pass exact Euclidean distance transform for a binary RGBA8 mask.
///
/// Pixels with red channel below 0.5 are background. The returned RGBA32Float texture
/// stores distance in red, zero in green/blue and the input foreground mask in alpha. A mask with
/// no background yields positive infinity. Each pixel scans its row and then its column;
/// the implementation is exact in floating-point precision but does not match OpenCV's
/// chamfer approximation bit-for-bit. Both passes execute in the graph without host readback.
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
    let intermediate = graph.create_texture(TextureDesc::rgba32_float_2d(
        desc.extent.width,
        desc.extent.height,
        TextureUsage::SAMPLED | TextureUsage::STORAGE,
    ))?;
    let output = graph.create_texture(TextureDesc::rgba32_float_2d(
        desc.extent.width,
        desc.extent.height,
        TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
    ))?;
    for (label, shader_name, source, read, write) in [
        (
            "object distance rows",
            "motionforge.object_distance_rows",
            include_str!("shaders/object_distance_rows.wgsl"),
            input,
            intermediate,
        ),
        (
            "object distance columns",
            "motionforge.object_distance_columns",
            include_str!("shaders/object_distance_columns.wgsl"),
            intermediate,
            output,
        ),
    ] {
        let shader = ShaderId::new(shader_name);
        graph.register_wgsl(shader.clone(), source)?;
        graph.add_compute_pass(ComputePass {
            label: label.into(),
            shader,
            reads: vec![read],
            writes: vec![write],
            workgroups: [
                desc.extent.width.div_ceil(16),
                desc.extent.height.div_ceil(16),
                1,
            ],
            parameters: Vec::new(),
        })?;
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
    let distance_desc = graph
        .texture_desc(distance)
        .ok_or(GraphError::UnknownTexture { texture: distance })?;
    if distance_desc.dimension != ResourceDimension::D2
        || distance_desc.format != PixelFormat::Rgba32Float
    {
        return Err(ObjectThresholdError::UnsupportedInput);
    }
    let blurred = crate::GaussianBlur::new(4, 1.0)
        .expect("fixed Gaussian is valid")
        .add_to_graph(graph, distance)?;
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
        reads: vec![blurred, distance],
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
    add_object_components_with_connectivity(graph, mask, iterations, 8)
}

fn add_object_components_with_connectivity(
    graph: &mut RenderGraph,
    mask: TextureId,
    iterations: u32,
    connectivity: u32,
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
    let propagate = ShaderId::new("motionforge.object_components_propagate");
    graph.register_wgsl(
        propagate.clone(),
        include_str!("shaders/object_components_propagate.wgsl"),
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
    let check = ShaderId::new("motionforge.object_components_check");
    graph.register_wgsl(
        check.clone(),
        include_str!("shaders/object_components_check.wgsl"),
    )?;
    graph.add_buffer_compute_pass(BufferComputePass {
        label: "check object component convergence".into(),
        shader: check,
        reads: vec![previous, next, dimensions],
        writes: vec![output],
        bindings: vec![
            BufferBinding::storage(0, previous, Access::Read),
            BufferBinding::storage(1, next, Access::Read),
            BufferBinding::storage(2, output, Access::Write),
            BufferBinding::storage(3, dimensions, Access::Read),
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
    for iteration in 0..iterations {
        graph.add_buffer_compute_pass(BufferComputePass {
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
        })?;
        std::mem::swap(&mut current, &mut previous);
    }
    let output = graph.create_buffer(BufferDesc::new(u64::from(count) * 4, usage))?;
    let check = ShaderId::new("motionforge.object_watershed_check");
    graph.register_wgsl(
        check.clone(),
        include_str!("shaders/object_watershed_check.wgsl"),
    )?;
    graph.add_buffer_compute_pass(BufferComputePass {
        label: "check object watershed convergence".into(),
        shader: check,
        reads: vec![current, previous, markers, dimensions, components],
        writes: vec![output],
        bindings: vec![
            BufferBinding::storage(0, current, Access::Read),
            BufferBinding::storage(1, previous, Access::Read),
            BufferBinding::storage(2, markers, Access::Read),
            BufferBinding::storage(3, output, Access::Write),
            BufferBinding::storage(4, dimensions, Access::Read),
            BufferBinding::storage(5, components, Access::Read),
        ],
        workgroups: [1, 1, 1],
        parameters: vec![],
    })?;
    Ok(output)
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
    let labels = add_object_components_with_connectivity(graph, inverted, iterations, 4)?;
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
/// The readback contains three `u32` words per pixel-side slot in row-major order:
/// `(cycle_id, active_and_rank, signed_area2)`. The high rank bit marks an active corner; inactive
/// slots use zero and nonzero low-bit values encode pipeline errors. Each foreground pixel
/// contributes at most four directed cell edges. The GPU computes cycle identity, rank, area, and corner compaction; host
/// code only groups records by cycle and rank when materializing rings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuObjectContourEdges {
    /// Storage buffer containing a packed three-word record per possible pixel-side edge.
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
        let mut rings = BTreeMap::<u32, Vec<(u32, GpuContourPoint, i32, Option<u32>)>>::new();
        for (slot, record) in words.as_chunks::<3>().0.iter().enumerate() {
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
                    expected: pixel_count * 12,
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
            rings.entry(record[0]).or_default().push((
                record[1] & 0x7fff_ffff,
                point,
                record[2] as i32,
                label,
            ));
        }
        let mut output = Vec::with_capacity(rings.len());
        for (cycle_id, mut vertices) in rings {
            vertices.sort_by_key(|(rank, _, _, _)| *rank);
            let Some((_, _, signed_area2, label)) = vertices.first().copied() else {
                continue;
            };
            if vertices
                .iter()
                .enumerate()
                .any(|(index, (rank, _, area, edge_label))| {
                    *area != signed_area2
                        || *edge_label != label
                        || (index > 0 && *rank == vertices[index - 1].0)
                })
            {
                return Err(GpuContourDecodeError::InvalidRing { cycle_id });
            }
            output.push(GpuContourRing {
                cycle_id,
                vertices: vertices.into_iter().map(|(_, point, _, _)| point).collect(),
                signed_area2,
                label,
            });
        }
        Ok(output)
    }
}

/// Maximum pixel count for four 16-byte edge records to fit a 128 MiB storage binding.
pub const MAX_GPU_OBJECT_CONTOUR_EDGE_PIXELS: u32 = 2_097_152;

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
        .checked_mul(16)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let byte_len = u64::from(edge_count)
        .checked_mul(12)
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
    let area_buffer = graph.create_buffer(BufferDesc::new(
        u64::from(edge_count) * 4,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC,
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
        writes: vec![count_buffer, area_buffer],
        bindings: vec![
            BufferBinding::storage(0, count_buffer, Access::Write),
            BufferBinding::storage(1, area_buffer, Access::Write),
        ],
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

    let area_shader = ShaderId::new("motionforge.object_cell_edges.accumulate_area");
    graph.register_wgsl(
        area_shader.clone(),
        include_str!("shaders/object_cell_edges_accumulate_area.wgsl"),
    )?;
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "measure contour cycle areas".into(),
        shader: area_shader,
        reads: vec![input],
        writes: vec![],
        buffer_bindings: vec![
            BufferBinding::storage(1, current, Access::Read),
            BufferBinding::storage(2, area_buffer, Access::ReadWrite),
        ],
        buffer_reads: vec![current, area_buffer],
        buffer_writes: vec![area_buffer],
        workgroups: [edge_count.div_ceil(256), 1, 1],
        parameters: dimensions.clone(),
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
            BufferBinding::storage(3, area_buffer, Access::Read),
            BufferBinding::storage(4, spare, Access::Write),
        ],
        buffer_reads: vec![current, count_buffer, area_buffer],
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
