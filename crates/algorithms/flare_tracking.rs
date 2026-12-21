//! Deterministic luminance-based source detection for procedural lens flares.

use crate::{FlareError, FlareSource, LUMINANCE_SOURCE_REDUCTION_WGSL, LUMINANCE_SOURCE_WGSL};
use fluxen_core::{PixelFormat, ResourceDimension, TextureDesc, TextureUsage};
use fluxen_gpu::{ComputePass, GraphError, RenderGraph, ShaderId, TextureId};

/// A GPU luminance extraction pass that produces confidence and luminance channels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LuminanceSourceExtraction {
    /// Detection threshold in normalized luminance.
    pub threshold: f32,
    /// Threshold transition width.
    pub softness: f32,
}

/// GPU reduction policy for converting source confidence into per-source visibility.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourceConfidenceReduction {
    /// Confidence at which a source starts contributing visibility.
    pub threshold: f32,
    /// Width of the smooth transition after [`Self::threshold`].
    pub softness: f32,
}

impl SourceConfidenceReduction {
    /// Creates a validated confidence-to-visibility reduction policy.
    pub fn new(threshold: f32, softness: f32) -> Result<Self, TrackingError> {
        if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
            return Err(TrackingError::InvalidValue {
                name: "source confidence threshold",
                value: threshold,
            });
        }
        if !softness.is_finite() || softness < 0.0 {
            return Err(TrackingError::InvalidValue {
                name: "source confidence softness",
                value: softness,
            });
        }
        Ok(Self {
            threshold,
            softness,
        })
    }

    /// Adds a compact `8x1` RGBA8 visibility texture to a neutral graph.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        confidence_map: TextureId,
        sources: &crate::FlareSourceSet,
    ) -> Result<TextureId, GraphError> {
        let input_desc = graph
            .texture_desc(confidence_map)
            .ok_or(GraphError::UnknownTexture {
                texture: confidence_map,
            })?;
        if input_desc.dimension != ResourceDimension::D2
            || input_desc.format != PixelFormat::Rgba32Float
        {
            return Err(GraphError::UnsupportedTextureFormat {
                texture: confidence_map,
            });
        }
        let shader = ShaderId::new("motionforge.lens_flare.source_confidence_reduction");
        graph.register_wgsl(shader.clone(), LUMINANCE_SOURCE_REDUCTION_WGSL)?;
        let output = graph.create_texture(TextureDesc::rgba8_2d(
            crate::MAX_FLARE_SOURCES as u32,
            1,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        let mut parameters = Vec::with_capacity(9 * 16);
        push_vec4(
            &mut parameters,
            [
                sources.as_slice().len() as f32,
                self.threshold,
                (self.threshold + self.softness).min(1.0),
                0.0,
            ],
        );
        for source in sources.as_slice() {
            push_vec4(&mut parameters, [source.x, source.y, 0.0, 0.0]);
        }
        for _ in sources.as_slice().len()..crate::MAX_FLARE_SOURCES {
            push_vec4(&mut parameters, [0.0; 4]);
        }
        graph.add_compute_pass(ComputePass {
            label: "lens flare source confidence reduction".into(),
            shader,
            reads: vec![confidence_map],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters,
        })?;
        Ok(output)
    }
}

impl LuminanceSourceExtraction {
    /// Creates a validated extraction configuration.
    pub fn new(threshold: f32, softness: f32) -> Result<Self, TrackingError> {
        let config = LuminanceTracking::new(threshold, softness, 1, 1, 0.0)?;
        Ok(Self {
            threshold: config.threshold,
            softness: config.softness,
        })
    }

    /// Adds one RGBA8-to-RGBA32Float extraction pass to a neutral graph.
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
        let shader = ShaderId::new("motionforge.lens_flare.source_extraction");
        graph.register_wgsl(shader.clone(), LUMINANCE_SOURCE_WGSL)?;
        let output = graph.create_texture(TextureDesc::rgba32_float_2d(
            input_desc.extent.width,
            input_desc.extent.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        let mut parameters = vec![0_u8; 16];
        parameters[0..4].copy_from_slice(&self.threshold.to_ne_bytes());
        parameters[4..8].copy_from_slice(&self.softness.to_ne_bytes());
        graph.add_compute_pass(ComputePass {
            label: "lens flare source luminance extraction".into(),
            shader,
            reads: vec![input],
            writes: vec![output],
            workgroups: [
                input_desc.extent.width.div_ceil(16),
                input_desc.extent.height.div_ceil(16),
                1,
            ],
            parameters,
        })?;
        Ok(output)
    }
}

/// Configuration for bright-region source detection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LuminanceTracking {
    /// Luminance at which a candidate source begins contributing.
    pub threshold: f32,
    /// Transition width above [`Self::threshold`].
    pub softness: f32,
    /// Pixel step used while scanning the input.
    pub downsample_scale: u32,
    /// Maximum number of returned sources.
    pub max_sources: usize,
    /// Previous-frame position weight in `[0, 1]`.
    pub temporal_stabilization: f32,
}

impl LuminanceTracking {
    /// Creates validated tracking configuration.
    pub fn new(
        threshold: f32,
        softness: f32,
        downsample_scale: u32,
        max_sources: usize,
        temporal_stabilization: f32,
    ) -> Result<Self, TrackingError> {
        if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
            return Err(TrackingError::InvalidValue {
                name: "tracking threshold",
                value: threshold,
            });
        }
        if !softness.is_finite() || softness < 0.0 {
            return Err(TrackingError::InvalidValue {
                name: "tracking softness",
                value: softness,
            });
        }
        if downsample_scale == 0 {
            return Err(TrackingError::ZeroDownsampleScale);
        }
        if max_sources == 0 {
            return Err(TrackingError::ZeroSourceLimit);
        }
        if !temporal_stabilization.is_finite() || !(0.0..=1.0).contains(&temporal_stabilization) {
            return Err(TrackingError::InvalidValue {
                name: "temporal stabilization",
                value: temporal_stabilization,
            });
        }
        Ok(Self {
            threshold,
            softness,
            downsample_scale,
            max_sources,
            temporal_stabilization,
        })
    }
}

/// A detected bright source in normalized image coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackedFlareSource {
    /// Source position suitable for [`FlareSource::new`].
    pub position: FlareSource,
    /// Normalized luminance score of the source.
    pub luminance: f32,
    /// Detection confidence after thresholding.
    pub confidence: f32,
}

/// Stateful detector that stabilizes source positions across frames.
#[derive(Clone, Debug, PartialEq)]
pub struct LuminanceTracker {
    config: LuminanceTracking,
    previous: Vec<TrackedFlareSource>,
}

impl LuminanceTracker {
    /// Creates an empty tracker with bounded temporal state.
    pub fn new(config: LuminanceTracking) -> Self {
        Self {
            config,
            previous: Vec::new(),
        }
    }

    /// Returns the immutable tracking configuration.
    pub const fn config(&self) -> LuminanceTracking {
        self.config
    }

    /// Clears temporal state before a new stream or discontinuity.
    pub fn reset(&mut self) {
        self.previous.clear();
    }

    /// Detects and temporally stabilizes bright sources in one RGBA8 frame.
    pub fn track(
        &mut self,
        input: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<TrackedFlareSource>, TrackingError> {
        let detected = detect_luminance_sources_rgba8(input, width, height, self.config)?;
        let stabilized = stabilize_sources(&self.previous, &detected, self.config);
        self.previous = stabilized.clone();
        Ok(stabilized)
    }
}

/// Detects bright source points without retaining frame data or global state.
pub fn detect_luminance_sources_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: LuminanceTracking,
) -> Result<Vec<TrackedFlareSource>, TrackingError> {
    let expected = width as usize * height as usize * 4;
    if input.len() != expected {
        return Err(TrackingError::InvalidInputLength {
            expected,
            actual: input.len(),
        });
    }
    if width == 0 || height == 0 {
        return Ok(Vec::new());
    }

    let step = config.downsample_scale;
    let mut candidates = Vec::new();
    for y in (0..height).step_by(step as usize) {
        for x in (0..width).step_by(step as usize) {
            let score = source_score(luminance(input, width, x, y), config);
            if score <= 0.0 || !is_local_maximum(input, width, height, x, y, step, config) {
                continue;
            }
            let position = FlareSource::new(
                (x as f32 + 0.5) / width as f32,
                (y as f32 + 0.5) / height as f32,
            )
            .map_err(TrackingError::Source)?;
            candidates.push(TrackedFlareSource {
                position,
                luminance: luminance(input, width, x, y),
                confidence: score,
            });
        }
    }

    candidates.sort_by(|left, right| {
        right
            .confidence
            .total_cmp(&left.confidence)
            .then_with(|| right.luminance.total_cmp(&left.luminance))
            .then_with(|| left.position.y.total_cmp(&right.position.y))
            .then_with(|| left.position.x.total_cmp(&right.position.x))
    });
    let suppression_radius = 2.0 * step as f32 / width.max(height) as f32;
    let mut selected = Vec::with_capacity(config.max_sources);
    for candidate in candidates {
        if selected.len() == config.max_sources {
            break;
        }
        if selected.iter().all(|other: &TrackedFlareSource| {
            distance(candidate.position, other.position) > suppression_radius
        }) {
            selected.push(candidate);
        }
    }
    Ok(selected)
}

/// Errors returned by luminance source detection and tracking.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TrackingError {
    /// A normalized configuration value was invalid.
    InvalidValue {
        /// Name of the invalid parameter.
        name: &'static str,
        /// Invalid value supplied for the named parameter.
        value: f32,
    },
    /// The scan step must be non-zero.
    ZeroDownsampleScale,
    /// At least one source must be requested.
    ZeroSourceLimit,
    /// The frame byte length did not match its extent.
    InvalidInputLength {
        /// Required input length in bytes.
        expected: usize,
        /// Actual input length in bytes.
        actual: usize,
    },
    /// The normalized source could not be represented.
    Source(FlareError),
}

impl std::fmt::Display for TrackingError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidValue { name, value } => write!(formatter, "invalid {name}: {value}"),
            Self::ZeroDownsampleScale => formatter.write_str("tracking downsample scale is zero"),
            Self::ZeroSourceLimit => formatter.write_str("tracking source limit is zero"),
            Self::InvalidInputLength { expected, actual } => {
                write!(
                    formatter,
                    "tracking input has {actual} bytes, expected {expected}"
                )
            }
            Self::Source(error) => write!(formatter, "invalid tracked source: {error}"),
        }
    }
}

impl std::error::Error for TrackingError {}

fn stabilize_sources(
    previous: &[TrackedFlareSource],
    current: &[TrackedFlareSource],
    config: LuminanceTracking,
) -> Vec<TrackedFlareSource> {
    current
        .iter()
        .map(|source| {
            let nearest = previous.iter().min_by(|left, right| {
                distance(source.position, left.position)
                    .total_cmp(&distance(source.position, right.position))
            });
            let Some(previous) = nearest else {
                return *source;
            };
            let weight = config.temporal_stabilization;
            let x = source.position.x * (1.0 - weight) + previous.position.x * weight;
            let y = source.position.y * (1.0 - weight) + previous.position.y * weight;
            TrackedFlareSource {
                position: FlareSource { x, y },
                luminance: source.luminance,
                confidence: source.confidence,
            }
        })
        .collect()
}

fn luminance(input: &[u8], width: u32, x: u32, y: u32) -> f32 {
    let offset = ((y * width + x) * 4) as usize;
    (0.2126 * f32::from(input[offset])
        + 0.7152 * f32::from(input[offset + 1])
        + 0.0722 * f32::from(input[offset + 2]))
        / 255.0
}

fn source_score(value: f32, config: LuminanceTracking) -> f32 {
    if value <= config.threshold {
        0.0
    } else if config.softness == 0.0 {
        1.0
    } else {
        ((value - config.threshold) / config.softness).clamp(0.0, 1.0)
    }
}

fn is_local_maximum(
    input: &[u8],
    width: u32,
    height: u32,
    x: u32,
    y: u32,
    step: u32,
    config: LuminanceTracking,
) -> bool {
    let value = source_score(luminance(input, width, x, y), config);
    for dy in [-1_i32, 0, 1] {
        for dx in [-1_i32, 0, 1] {
            if dx == 0 && dy == 0 {
                continue;
            }
            let nx = x as i32 + dx * step as i32;
            let ny = y as i32 + dy * step as i32;
            if nx >= 0
                && ny >= 0
                && (nx as u32) < width
                && (ny as u32) < height
                && source_score(luminance(input, width, nx as u32, ny as u32), config) > value
            {
                return false;
            }
        }
    }
    true
}

fn distance(left: FlareSource, right: FlareSource) -> f32 {
    let dx = left.x - right.x;
    let dy = left.y - right.y;
    (dx * dx + dy * dy).sqrt()
}

fn push_vec4(parameters: &mut Vec<u8>, value: [f32; 4]) {
    parameters.extend(value.into_iter().flat_map(f32::to_ne_bytes));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Vec<u8> {
        let mut pixels = vec![0; 16 * 8 * 4];
        for (x, y, value) in [(4, 4, 255), (12, 2, 220)] {
            let offset = ((y * 16 + x) * 4) as usize;
            pixels[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
        }
        pixels
    }

    #[test]
    fn detects_bright_sources_in_deterministic_order() {
        let config = LuminanceTracking::new(0.5, 0.1, 1, 4, 0.0).unwrap();
        let sources = detect_luminance_sources_rgba8(&fixture(), 16, 8, config).unwrap();
        assert_eq!(sources.len(), 2);
        assert!(sources[0].luminance > sources[1].luminance);
        assert!((sources[0].position.x - 0.28125).abs() < f32::EPSILON);
    }

    #[test]
    fn tracker_smooths_motion_and_reset_removes_history() {
        let config = LuminanceTracking::new(0.5, 0.0, 1, 1, 0.5).unwrap();
        let mut tracker = LuminanceTracker::new(config);
        let first = tracker.track(&fixture(), 16, 8).unwrap().remove(0);
        let mut next = vec![0; 16 * 8 * 4];
        let offset = ((5 * 16 + 4) * 4) as usize;
        next[offset..offset + 4].copy_from_slice(&[255, 255, 255, 255]);
        let second = tracker.track(&next, 16, 8).unwrap().remove(0);
        assert!(second.position.y > first.position.y);
        assert!(second.position.y < (5.5 / 8.0));
        tracker.reset();
        let after_reset = tracker.track(&next, 16, 8).unwrap().remove(0);
        assert_eq!(
            after_reset.position,
            FlareSource::new(0.28125, 0.6875).unwrap()
        );
    }

    #[test]
    fn source_extraction_emits_a_backend_neutral_float_pass() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                17,
                9,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let output = LuminanceSourceExtraction::new(0.7, 0.1)
            .unwrap()
            .add_to_graph(&mut graph, input)
            .unwrap();
        let plan = graph.finish().unwrap();

        assert_eq!(
            plan.textures()
                .iter()
                .find(|texture| texture.id == output)
                .unwrap()
                .desc
                .format,
            PixelFormat::Rgba32Float
        );
        assert_eq!(plan.passes().len(), 1);
        assert!(matches!(
            &plan.passes()[0],
            fluxen_gpu::Pass::Compute(pass)
                if pass.shader.as_str() == "motionforge.lens_flare.source_extraction"
                    && pass.reads == vec![input]
                    && pass.writes == vec![output]
                    && pass.parameters.len() == 16
        ));
    }

    #[test]
    fn source_confidence_reduction_emits_a_compact_graph_resource() {
        let mut graph = RenderGraph::new();
        let confidence = graph
            .import_texture(TextureDesc::rgba32_float_2d(32, 16, TextureUsage::SAMPLED))
            .unwrap();
        let sources = crate::FlareSourceSet::new(vec![
            FlareSource::new(0.25, 0.5).unwrap(),
            FlareSource::new(0.75, 0.5).unwrap(),
        ])
        .unwrap();
        let output = SourceConfidenceReduction::new(0.4, 0.2)
            .unwrap()
            .add_to_graph(&mut graph, confidence, &sources)
            .unwrap();
        let plan = graph.finish().unwrap();

        let output_resource = plan
            .textures()
            .iter()
            .find(|texture| texture.id == output)
            .unwrap();
        assert_eq!(output_resource.desc.extent.width, 8);
        assert_eq!(output_resource.desc.extent.height, 1);
        assert_eq!(output_resource.desc.format, PixelFormat::Rgba8);
        assert!(matches!(
            &plan.passes()[0],
            fluxen_gpu::Pass::Compute(pass)
                if pass.shader.as_str() == "motionforge.lens_flare.source_confidence_reduction"
                    && pass.reads == vec![confidence]
                    && pass.writes == vec![output]
                    && pass.parameters.len() == 9 * 16
        ));
    }
}
