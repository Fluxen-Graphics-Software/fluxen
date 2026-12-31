//! Depth-band defocus of straight sRGB color with a destination alpha mask.
use super::{
    SceneGraphError, color_image, sampled, sampled_metric_depth, sampled_texture, workgroups,
};
use fluxen_core::{AlphaMode, ChannelRole, ImageKind, PixelFormat};
use fluxen_gpu::{ComputePass, GraphNode, RenderGraph, ShaderId, TextureId};

const WGSL: &str = include_str!("../../shaders/z_defocus_wgsl.wgsl");

/// Invalid settings or graph admission for a depth defocus pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ZDefocusError {
    /// Focus must be positive and normal in meters.
    Focus,
    /// Radius must be at most 16 pixels.
    Radius,
    /// An input has incompatible layout, usage, metadata or extent, or a
    /// graph declaration failed.
    Graph(SceneGraphError),
}

impl std::fmt::Display for ZDefocusError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Focus => f.write_str("Expected a positive normal focus distance in meters"),
            Self::Radius => f.write_str("Expected a radius from 0 to 16 pixels"),
            Self::Graph(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for ZDefocusError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Graph(error) => Some(error),
            _ => None,
        }
    }
}

impl From<SceneGraphError> for ZDefocusError {
    fn from(error: SceneGraphError) -> Self {
        Self::Graph(error)
    }
}

/// Validated focus distance and maximum disk radius.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZDefocus {
    focus_m: f32,
    max_radius_px: u32,
}

impl ZDefocus {
    /// Set the plane of focus in meters and the largest radius in pixels.
    /// Zero radius copies the input, including pixels without depth.
    ///
    /// # Errors
    ///
    /// Reject focus outside the positive normal f32 range and radii above 16.
    pub fn new(focus_m: f32, max_radius_px: u32) -> Result<Self, ZDefocusError> {
        if !focus_m.is_normal() || focus_m < 0. {
            return Err(ZDefocusError::Focus);
        }
        if max_radius_px > 16 {
            return Err(ZDefocusError::Radius);
        }
        Ok(Self {
            focus_m,
            max_radius_px,
        })
    }
}

struct DefocusPass {
    image: TextureId,
    depth: TextureId,
    mask: Option<TextureId>,
    settings: ZDefocus,
}

impl GraphNode for DefocusPass {
    type Output = TextureId;
    type Error = SceneGraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<TextureId, SceneGraphError> {
        let extent = sampled(graph, self.image, PixelFormat::Rgba8)?.extent;
        if sampled_metric_depth(graph, self.depth)?.extent != extent {
            return Err(SceneGraphError::Texture(self.depth));
        }
        let mut reads = vec![self.image, self.depth];
        if let Some(mask) = self.mask {
            if sampled_texture(graph, mask, PixelFormat::Rgba8)?.extent != extent
                || graph.image_desc(mask).is_some_and(|image| {
                    !matches!(image.kind, ImageKind::Mask | ImageKind::Color)
                        || image.color.alpha_mode == AlphaMode::Opaque
                        || image.channels
                            != [
                                ChannelRole::Red,
                                ChannelRole::Green,
                                ChannelRole::Blue,
                                ChannelRole::Alpha,
                            ]
                })
            {
                return Err(SceneGraphError::Texture(mask));
            }
            reads.push(mask);
        }
        let output_desc = color_image(extent.width, extent.height)?;
        let (name, mask_binding, amount) = if self.mask.is_some() {
            (
                "fluxen.z-defocus.mask.v1",
                "@group(0) @binding(4) var matte: texture_2d<f32>;",
                "textureLoad(matte, pixel, 0).a",
            )
        } else {
            ("fluxen.z-defocus.v1", "", "1.0")
        };
        let source = WGSL
            .replace("MASK_BINDING", mask_binding)
            .replace("MASK_AMOUNT", amount);
        let shader = ShaderId::new(name);
        graph.register_wgsl(shader.clone(), source)?;
        let output = graph.create_image(output_desc)?;
        graph.add_compute_pass(ComputePass {
            label: "Z defocus".into(),
            shader,
            reads,
            writes: vec![output],
            parameters: [
                self.settings.focus_m,
                self.settings.max_radius_px as f32,
                0.,
                0.,
            ]
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect(),
            workgroups: workgroups(extent.width, extent.height),
        })?;
        Ok(output)
    }
}

/// Attach one bounded gather producing a fresh straight sRGB RGBA8 image.
///
/// Supply equal-sized sampled straight sRGB RGBA8 color and a typed
/// Linear/Opaque R32Float Depth plane in camera-space meters. Both planes
/// use a shared raster and frame. An optional RGBA8 mask uses its alpha
/// channel as coverage. A zero maximum radius or zero destination mask
/// alpha copies the source exactly, including hidden RGB and missing depth.
/// Otherwise, a zero, negative or subnormal destination depth gives
/// transparent black. Supply finite depths for portable GPU results.
///
/// Round the capped defocus radius to the nearest integer, with ties upward.
/// Zero radius preserves the original texel. Only in-bounds disk taps from
/// the same signed radius band contribute. Average premultiplied encoded
/// components, mix by destination mask alpha, and unassociate once.
///
/// This approximation separates focus and foreground/background bands. It
/// does not recover hidden surfaces or model continuous lens occlusion.
/// Depth and radius use f32, so transitions near rounding ties can differ
/// from an f64 reference. Each destination examines at most 33 by 33 taps.
///
/// # Errors
///
/// Reject invalid layouts, usage, extents, format or semantic metadata before
/// adding resources. Attachment failures roll back this operation.
pub fn add_z_defocus_to_graph(
    graph: &mut RenderGraph,
    image: TextureId,
    depth: TextureId,
    mask: Option<TextureId>,
    settings: ZDefocus,
) -> Result<TextureId, ZDefocusError> {
    graph
        .attach(DefocusPass {
            image,
            depth,
            mask,
            settings,
        })
        .map_err(Into::into)
}
