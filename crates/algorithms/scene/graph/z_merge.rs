//! Depth-ordered compositing of two straight color and metric depth pairs.
use super::{SceneGraphError, color_image, depth_image, sampled, sampled_metric_depth, workgroups};
use fluxen_core::{ColorSpace, PixelFormat};
use fluxen_gpu::{ComputePass, GraphError, GraphNode, RenderGraph, ShaderId, TextureId};

const WGSL: &str = include_str!("../../shaders/z_merge_wgsl.wgsl");

/// Graph-local color and depth outputs of one flattened depth merge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZMergeOutputs {
    /// Straight color in the common input format and color space.
    pub color: TextureId,
    /// Nearest nonzero coverage depth in meters, or zero for a miss.
    pub depth: TextureId,
}

struct ZMerge {
    reads: [TextureId; 4],
}

impl GraphNode for ZMerge {
    type Output = ZMergeOutputs;
    type Error = SceneGraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<ZMergeOutputs, SceneGraphError> {
        let [a, za, b, zb] = self.reads;
        let format = graph
            .texture_desc(a)
            .ok_or(GraphError::UnknownTexture { texture: a })?
            .format;
        let (color_shader, storage, color_space) = match format {
            PixelFormat::Rgba8 => ("fluxen.z-merge.rgba8.v1", "rgba8unorm", ColorSpace::Srgb),
            PixelFormat::Rgba32Float => (
                "fluxen.z-merge.rgba32f.v1",
                "rgba32float",
                ColorSpace::Linear,
            ),
            _ => return Err(SceneGraphError::Texture(a)),
        };
        let extent = sampled(graph, a, format)?.extent;
        if sampled(graph, b, format)?.extent != extent {
            return Err(SceneGraphError::Texture(b));
        }
        for texture in [za, zb] {
            if sampled_metric_depth(graph, texture)?.extent != extent {
                return Err(SceneGraphError::Texture(texture));
            }
        }
        let mut color = color_image(extent.width, extent.height)?;
        color.texture.format = format;
        color.color.color_space = color_space;
        let depth = depth_image(extent.width, extent.height)?;
        let groups = workgroups(extent.width, extent.height);
        let mut plane = |name: &str,
                         storage: &str,
                         controls: [u32; 4],
                         image|
         -> Result<TextureId, GraphError> {
            let shader = ShaderId::new(name);
            graph.register_wgsl(
                shader.clone(),
                WGSL.replace("Z_MERGE_OUTPUT_FORMAT", storage),
            )?;
            let output = graph.create_image(image)?;
            graph.add_compute_pass(ComputePass {
                label: name.into(),
                shader,
                reads: self.reads.to_vec(),
                writes: vec![output],
                parameters: controls.into_iter().flat_map(u32::to_ne_bytes).collect(),
                workgroups: groups,
            })?;
            Ok(output)
        };
        Ok(ZMergeOutputs {
            color: plane(
                color_shader,
                storage,
                [0, u32::from(format == PixelFormat::Rgba8), 0, 0],
                color,
            )?,
            depth: plane("fluxen.z-merge.depth.v1", "r32float", [1, 0, 0, 0], depth)?,
        })
    }
}

/// Merge two matching sampled color/depth pairs into a straight color image
/// and an independent R32Float metric depth plane.
///
/// Supply either two straight sRGB RGBA8 images or two straight linear
/// RGBA32Float images. Untagged color textures use the format's corresponding
/// convention. Both depth images must be tagged Depth with a single Depth
/// channel and Linear/Opaque metadata. All four images have the same D2
/// extent. Supply pixel-aligned color and depth in each pair. Both pairs
/// must use the same raster, camera and projection, frame time and
/// camera-space depth convention in meters. The caller ensures that
/// registration and provenance.
///
/// Supply finite color samples with alpha in [0, 1] and finite, normal
/// nonzero depths for portable GPU results. A layer covers the pixel when
/// alpha is at least the smallest positive normal f32 and at most one,
/// and depth is positive. Zero depth means no hit. Alpha below that
/// threshold, alpha above one and negative depth are misses.
///
/// The nearer covered layer is composited over the farther layer and A
/// wins exact depth ties. Blend associated components in the stored transfer
/// domain and unassociate the result. Isolated valid color passes through.
/// For RGBA8 the shader applies floor(scaled + 0.5) to its computed f32
/// byte-scale value, then stores it as UNORM. RGBA32Float retains signed and
/// HDR values without byte rounding.
///
/// Depth is chosen from the input coverage and nearest depth before any
/// color quantization. Two misses produce transparent black and zero depth.
/// The result flattens the layers and retains only the nearest distance.
///
/// # Errors
///
/// Reject incompatible extents, layouts, usage, formats or semantic metadata
/// without changing the graph. Attachment rolls back both outputs together.
pub fn add_z_merge_to_graph(
    graph: &mut RenderGraph,
    a_color: TextureId,
    a_depth: TextureId,
    b_color: TextureId,
    b_depth: TextureId,
) -> Result<ZMergeOutputs, SceneGraphError> {
    graph.attach(ZMerge {
        reads: [a_color, a_depth, b_color, b_depth],
    })
}
