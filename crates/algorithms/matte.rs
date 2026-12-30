//! RGBA8 keying and polygon coverage on the input pixel grid.

use super::{ComputePass, GraphError, PixelFormat, RenderGraph, ResourceDimension, ShaderId};
use super::{TextureDesc, TextureId, TextureUsage};
use fluxen_gpu::GraphNode;

/// Invalid key controls, polygon geometry or graph resources.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MatteError {
    /// Tolerance and softness must be finite and in [0, 1].
    InvalidKey,
    /// The polygon needs 3–32 normalized vertices with non-collinear support.
    InvalidPolygon,
    /// Feather must be finite and in [0, 256] pixels.
    InvalidFeather,
    /// The input or graph cannot support the requested dispatch.
    Graph(GraphError),
}

impl std::fmt::Display for MatteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidKey => f.write_str("Expected key tolerance and softness from 0 to 1"),
            Self::InvalidPolygon => f.write_str("Expected 3–32 normalized non-collinear vertices"),
            Self::InvalidFeather => f.write_str("Expected feather from 0 to 256 px"),
            Self::Graph(error) => write!(f, "Matte graph error: {error}"),
        }
    }
}

impl std::error::Error for MatteError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Graph(error) => Some(error),
            _ => None,
        }
    }
}

impl From<GraphError> for MatteError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
}

/// Attenuate stored alpha by encoded RGB distance, retaining RGB even at zero alpha.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Keyer {
    color: [u8; 3],
    tolerance: f32,
    softness: f32,
}

impl Keyer {
    /// Size of the fixed two-vector parameter block.
    pub const UNIFORM_BYTES: usize = 32;

    /// Use an encoded RGB8 key. Tolerance sets the inclusive transparent cutoff.
    /// Softness is the width of the linear ramp above that cutoff, or zero for
    /// a hard cut. Both distances are fractions of the RGB cube diagonal.
    ///
    /// # Errors
    ///
    /// Returns [MatteError::InvalidKey] for a nonfinite or out-of-range distance.
    pub fn new(color: [u8; 3], tolerance: f32, softness: f32) -> Result<Self, MatteError> {
        if ![tolerance, softness]
            .iter()
            .all(|v| (0.0..=1.0).contains(v))
        {
            return Err(MatteError::InvalidKey);
        }
        Ok(Self {
            color,
            tolerance,
            softness,
        })
    }

    /// Attach one same-extent RGBA8 pass. The input stores straight encoded RGB.
    /// The caller owns the transfer function and any required alpha conversion.
    ///
    /// # Errors
    ///
    /// Reject unknown or unsampleable inputs, unsupported texture layouts and
    /// graph failures without retaining partial resources.
    pub fn add_to_graph(
        &self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, MatteError> {
        let [r, g, b] = self.color.map(f32::from);
        let parameters = [r, g, b, self.tolerance, self.softness, 0.0, 0.0, 0.0]
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect();
        graph.attach(MattePass {
            input,
            shader: "fluxen.keyer.v1",
            source: include_str!("shaders/keyer.wgsl"),
            parameters,
        })
    }
}

/// An even-odd polygon in normalized top-left coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct Roto {
    points: Vec<[f32; 2]>,
    invert: bool,
    feather_px: f32,
}

impl Roto {
    /// Size of the header and 32 directed edge records.
    pub const UNIFORM_BYTES: usize = 16 + 32 * 16;

    /// Close the polygon from its last vertex to its first. Allow repeated
    /// vertices and self-intersections. Invert coverage after feathering.
    /// Feather is the full width of the centered transition in pixels.
    ///
    /// # Errors
    ///
    /// Reject invalid vertex counts, coordinates outside [0, 1], collinearity
    /// and feather outside [0, 256]. All components must be finite.
    pub fn new(points: &[[f32; 2]], invert: bool, feather_px: f32) -> Result<Self, MatteError> {
        if !(3..=32).contains(&points.len())
            || !points.iter().flatten().all(|v| (0.0..=1.0).contains(v))
        {
            return Err(MatteError::InvalidPolygon);
        }
        if !(0.0..=256.0).contains(&feather_px) {
            return Err(MatteError::InvalidFeather);
        }
        let [x, y] = points[0].map(f64::from);
        let second = points
            .iter()
            .find(|p| **p != points[0])
            .ok_or(MatteError::InvalidPolygon)?;
        let [u, v] = second.map(f64::from);
        if points.iter().all(|p| {
            let [a, b] = p.map(f64::from);
            (a - x) * (v - y) == (b - y) * (u - x)
        }) {
            return Err(MatteError::InvalidPolygon);
        }
        Ok(Self {
            points: points.to_vec(),
            invert,
            feather_px,
        })
    }

    /// Use the input extent and ignore its pixels. Evaluate at pixel centers
    /// using half-open crossings. Return coverage replicated in all four
    /// RGBA8 channels. The output is a mask carrier.
    ///
    /// # Errors
    ///
    /// Reject unknown or unsampleable inputs, unsupported texture layouts and
    /// graph failures without retaining partial resources.
    pub fn add_to_graph(
        &self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, MatteError> {
        let mut parameters = Vec::with_capacity(Self::UNIFORM_BYTES);
        parameters.extend((self.points.len() as u32).to_ne_bytes());
        parameters.extend(u32::from(self.invert).to_ne_bytes());
        parameters.extend(self.feather_px.to_ne_bytes());
        parameters.extend(0_u32.to_ne_bytes());
        for (start, end) in self.points.iter().zip(self.points.iter().cycle().skip(1)) {
            parameters.extend(start.iter().chain(end).flat_map(|v| v.to_ne_bytes()));
        }
        parameters.resize(Self::UNIFORM_BYTES, 0);
        graph.attach(MattePass {
            input,
            shader: "fluxen.roto.v1",
            source: include_str!("shaders/roto.wgsl"),
            parameters,
        })
    }
}

struct MattePass {
    input: TextureId,
    shader: &'static str,
    source: &'static str,
    parameters: Vec<u8>,
}

impl GraphNode for MattePass {
    type Output = TextureId;
    type Error = MatteError;

    fn attach(self, graph: &mut RenderGraph) -> Result<TextureId, MatteError> {
        let input = self.input;
        let desc = graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        if desc.dimension != ResourceDimension::D2
            || desc.format != PixelFormat::Rgba8
            || desc.mip_levels != 1
            || desc.array_layers != 1
        {
            return Err(GraphError::UnsupportedTextureFormat { texture: input }.into());
        }
        if !desc.usage.contains(TextureUsage::SAMPLED) {
            return Err(GraphError::MissingTextureUsage {
                texture: input,
                required: TextureUsage::SAMPLED,
            }
            .into());
        }
        let shader = ShaderId::new(self.shader);
        graph.register_wgsl(shader.clone(), self.source)?;
        let output = graph.create_texture(TextureDesc {
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
            ..desc
        })?;
        graph.add_compute_pass(ComputePass {
            label: self.shader.into(),
            shader,
            reads: vec![input],
            writes: vec![output],
            workgroups: [
                desc.extent.width.div_ceil(16),
                desc.extent.height.div_ceil(16),
                1,
            ],
            parameters: self.parameters,
        })?;
        Ok(output)
    }
}
