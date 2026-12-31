//! Graph attachment for perspective cards and depth operations.

mod defocus;
mod depth_matte;
mod z_merge;
pub use defocus::{ZDefocus, ZDefocusError, add_z_defocus_to_graph};
pub use depth_matte::{DepthMatte, DepthMatteError};
pub use z_merge::{ZMergeOutputs, add_z_merge_to_graph};

use super::{Camera, Card, Error, RenderSettings, Transform3D, area, geometry};
use fluxen_core::{
    AlphaMode, ChannelRole, ColorMetadata, ColorSpace, ImageDesc, ImageKind, PixelFormat,
    ResourceDimension, TextureDesc, TextureUsage,
};
use fluxen_gpu::{ComputePass, GraphError, GraphNode, RenderGraph, ShaderId, TextureId};

const CARD_WGSL: &str = include_str!("../shaders/scene_card_wgsl.wgsl");
const PROJECTOR_WGSL: &str = include_str!("../shaders/scene_projector_wgsl.wgsl");
const DEPTH_WGSL: &str = include_str!("../shaders/scene_depth_wgsl.wgsl");
fn output_usage() -> TextureUsage {
    TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC
}

/// Graph-local outputs for the requested planes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SceneOutputs {
    /// Straight sRGB RGBA8, absent when color was not requested.
    pub color: Option<TextureId>,
    /// Nearest nonzero-coverage camera depth in meters, zero for no hit.
    pub depth: Option<TextureId>,
}

/// Validation and graph errors for a perspective card render or depth display.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SceneGraphError {
    /// The camera, raster, card count, geometry or texture count is invalid.
    Scene(Error),
    /// Neither color nor depth was requested.
    NoOutputs,
    /// Accumulating a local inverse transform overflowed in f64.
    TransformOverflow {
        /// Zero-based index in the ordered scene.
        card: usize,
        /// Zero-based index in this card's local-to-parent transform chain.
        transform: usize,
    },
    /// The inverse camera-to-card rows cannot be represented on the GPU.
    Precision(usize),
    /// The sampled texture has an incompatible format, layout or metadata.
    Texture(TextureId),
    /// The depth display requires finite limits with 0.001 ≤ near < far ≤ 100000 m.
    DepthLimits,
    /// A graph-local resource, shader or pass declaration failed.
    Graph(GraphError),
}

impl std::fmt::Display for SceneGraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Scene(error) => write!(f, "Invalid scene input: {error:?}"),
            Self::NoOutputs => f.write_str("Request color, depth or both"),
            Self::TransformOverflow { card, transform } => {
                write!(
                    f,
                    "Non-finite accumulated transform at card {card}, transform {transform}"
                )
            }
            Self::Precision(index) => write!(f, "Card {index} transform outside GPU precision"),
            Self::Texture(texture) => write!(f, "Incompatible scene texture {texture:?}"),
            Self::DepthLimits => f.write_str("Expected 0.001 ≤ near < far ≤ 100000 m"),
            Self::Graph(error) => write!(f, "Scene graph error: {error}"),
        }
    }
}

impl std::error::Error for SceneGraphError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Graph(error) => Some(error),
            _ => None,
        }
    }
}

impl From<GraphError> for SceneGraphError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
}

#[derive(Clone, Copy)]
struct Matrix([[f64; 4]; 4]);

impl Matrix {
    const ID: Self = Self([
        [1., 0., 0., 0.],
        [0., 1., 0., 0.],
        [0., 0., 1., 0.],
        [0., 0., 0., 1.],
    ]);

    fn times(self, other: Self) -> Self {
        Self(std::array::from_fn(|r| {
            std::array::from_fn(|c| (0..4).map(|k| self.0[r][k] * other.0[k][c]).sum())
        }))
    }

    fn rotation(degrees: [f32; 3]) -> Self {
        let mut out = Self::ID;
        for (axis, angle) in degrees.into_iter().enumerate() {
            let (s, c) = geometry::axis_rotation(angle, angle);
            let (i, j) = ((axis + 1) % 3, (axis + 2) % 3);
            let mut r = Self::ID;
            r.0[i][i] = c;
            r.0[i][j] = -s;
            r.0[j][i] = s;
            r.0[j][j] = c;
            out = r.times(out);
        }
        out
    }

    fn camera(camera: Camera) -> Self {
        let mut out = Self::rotation(camera.rotation_deg);
        for (row, v) in out.0.iter_mut().zip(camera.position_m) {
            row[3] = v.into();
        }
        out
    }

    fn inverse(transform: Transform3D) -> Self {
        let r = Self::rotation(transform.rotation_deg);
        let mut out = Self::ID;
        for (i, s) in transform.scale.into_iter().enumerate() {
            for (j, t) in transform.translation_m.into_iter().enumerate() {
                out.0[i][j] = r.0[j][i] / f64::from(s);
                out.0[i][3] -= out.0[i][j] * f64::from(t);
            }
        }
        out
    }
}

fn sampled_texture(
    graph: &RenderGraph,
    texture: TextureId,
    format: PixelFormat,
) -> Result<TextureDesc, SceneGraphError> {
    let desc = graph
        .texture_desc(texture)
        .ok_or(GraphError::UnknownTexture { texture })?;
    if desc.dimension != ResourceDimension::D2
        || desc.format != format
        || desc.mip_levels != 1
        || desc.array_layers != 1
        || area(desc.extent.width, desc.extent.height).is_none()
    {
        return Err(SceneGraphError::Texture(texture));
    }
    if !desc.usage.contains(TextureUsage::SAMPLED) {
        return Err(GraphError::MissingTextureUsage {
            texture,
            required: TextureUsage::SAMPLED,
        }
        .into());
    }
    Ok(desc)
}

fn sampled(
    graph: &RenderGraph,
    texture: TextureId,
    format: PixelFormat,
) -> Result<TextureDesc, SceneGraphError> {
    let desc = sampled_texture(graph, texture, format)?;
    if let Some(image) = graph.image_desc(texture) {
        let valid = if format == PixelFormat::R32Float {
            image.kind == ImageKind::Depth && image.channels == [ChannelRole::Depth]
        } else {
            let color_space = if format == PixelFormat::Rgba32Float {
                ColorSpace::Linear
            } else {
                ColorSpace::Srgb
            };
            image.kind == ImageKind::Color
                && image.color.color_space == color_space
                && image.color.alpha_mode == AlphaMode::Straight
                && image.channels
                    == [
                        ChannelRole::Red,
                        ChannelRole::Green,
                        ChannelRole::Blue,
                        ChannelRole::Alpha,
                    ]
        };
        if !valid {
            return Err(SceneGraphError::Texture(texture));
        }
    }
    Ok(desc)
}

fn sampled_metric_depth(
    graph: &RenderGraph,
    texture: TextureId,
) -> Result<TextureDesc, SceneGraphError> {
    let desc = sampled(graph, texture, PixelFormat::R32Float)?;
    if graph.image_desc(texture).is_none_or(|image| {
        image.color.color_space != ColorSpace::Linear || image.color.alpha_mode != AlphaMode::Opaque
    }) {
        return Err(SceneGraphError::Texture(texture));
    }
    Ok(desc)
}

fn color_image(width: u32, height: u32) -> Result<ImageDesc, GraphError> {
    let mut image = ImageDesc::rgba8_color(width, height).map_err(GraphError::InvalidDescriptor)?;
    image.texture.usage = output_usage();
    Ok(image)
}

fn depth_image(width: u32, height: u32) -> Result<ImageDesc, GraphError> {
    let mut texture = TextureDesc::rgba8_2d(width, height, output_usage());
    texture.format = PixelFormat::R32Float;
    ImageDesc::new(
        texture,
        ImageKind::Depth,
        ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Opaque,
        },
        vec![ChannelRole::Depth],
    )
    .map_err(GraphError::InvalidDescriptor)
}

fn shader_source(count: usize, format: &str, depth: bool, projected: bool) -> String {
    let mut bindings = String::new();
    let mut cases = String::new();
    for slot in 1..count {
        bindings.push_str(&format!(
            "@group(0) @binding({}) var layer{slot}: texture_2d<f32>;\n",
            slot + 2
        ));
        cases.push_str(&format!(
            "case {slot}u: {{ return filtered(layer{slot}, local, extent); }}\n"
        ));
    }
    let source = if projected {
        let mut sizes = String::new();
        for slot in 1..count {
            sizes.push_str(&format!(
                "case {slot}u: {{ return vec2<f32>(textureDimensions(layer{slot})); }}\n"
            ));
        }
        let extension = PROJECTOR_WGSL.replace("SIZE_CASES", &sizes);
        let source = CARD_WGSL
            .replace(
                "cards: array<Card, 4>,",
                "cards: array<Card, 4>,\n    projectors: array<Projector, 4>,",
            )
            .replace(
                "let color = shade(u32(card.size_slot.z), local, card.size_slot.xy);",
                "let color = projected_sample(i, point, local);",
            );
        format!("{source}\n{extension}")
    } else {
        CARD_WGSL.to_owned()
    };
    source
        .replace("BINDINGS", &bindings)
        .replace("CASES", &cases)
        .replace("FORMAT", format)
        .replace("WRITE_DEPTH", if depth { "true" } else { "false" })
}

fn workgroups(width: u32, height: u32) -> [u32; 3] {
    [width.div_ceil(16), height.div_ceil(16), 1]
}

fn projector_list(
    count: usize,
    projectors: &[Option<Camera>],
) -> Result<Option<&[Option<Camera>]>, SceneGraphError> {
    if projectors.len() != count {
        return Err(SceneGraphError::Scene(Error::ProjectorCount));
    }
    Ok(projectors.iter().any(Option::is_some).then_some(projectors))
}

// Called after checked_projection has bounded the scene to four cards.
fn projector_blocks(
    view: Camera,
    projectors: &[Option<Camera>],
) -> Result<[[f32; 16]; 4], SceneGraphError> {
    let mut blocks = [[0.; 16]; 4];
    let view = Matrix::camera(view);
    for (index, &projector) in projectors.iter().enumerate() {
        let Some(projector) = projector else {
            continue;
        };
        if !geometry::valid_camera(projector) {
            return Err(SceneGraphError::Scene(Error::Projector(index)));
        }
        let inverse = Matrix::inverse(Transform3D {
            translation_m: projector.position_m,
            rotation_deg: projector.rotation_deg,
            scale: [1.; 3],
        });
        let relative = inverse.times(view);
        let block = &mut blocks[index];
        for (output, row) in block
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(&relative.0[..3])
        {
            let vector = row.map(|v| v as f32);
            if !vector.iter().all(|v| v.is_finite()) {
                return Err(SceneGraphError::Scene(Error::Projector(index)));
            }
            output.copy_from_slice(&vector);
        }
        let ratio = f64::from(projector.focal_mm) / f64::from(projector.aperture_mm);
        block[12..].copy_from_slice(&[ratio as f32, projector.near_m, projector.far_m, 1.]);
    }
    Ok(blocks)
}

fn checked_projection(
    camera: Camera,
    settings: RenderSettings,
    cards: &[Card<'_>],
) -> Result<Vec<[[f32; 4]; 3]>, SceneGraphError> {
    geometry::validate_scene(camera, settings, cards.len()).map_err(SceneGraphError::Scene)?;
    let camera = Matrix::camera(camera);
    let mut projection = Vec::with_capacity(cards.len());
    for (index, &card) in cards.iter().enumerate() {
        if !geometry::valid_card(card) {
            return Err(SceneGraphError::Scene(Error::Geometry(index)));
        }
        let mut local = Matrix::ID;
        for (step, &transform) in card.transforms.iter().enumerate() {
            if !geometry::valid_transform(transform) {
                return Err(SceneGraphError::Scene(Error::Geometry(index)));
            }
            local = local.times(Matrix::inverse(transform));
            if !local.0.iter().flatten().all(|v| v.is_finite()) {
                return Err(SceneGraphError::TransformOverflow {
                    card: index,
                    transform: step,
                });
            }
        }
        let local = local.times(camera);
        let mut rows = [[0.; 4]; 3];
        for (row, source) in rows.iter_mut().zip(&local.0) {
            *row = source.map(|v| v as f32);
            if !row.iter().all(|v| v.is_finite())
                || row[..3].iter().all(|v| v.abs() < f32::MIN_POSITIVE)
            {
                return Err(SceneGraphError::Precision(index));
            }
        }
        projection.push(rows);
    }
    Ok(projection)
}

/// Validate GPU projection before declaring textures or starting a render.
///
/// Uses the same camera, extent, card and transform checks as
/// [add_scene_to_graph]. Reports the first nonfinite inverse accumulation
/// with its card and transform indices. A finite chain that cannot be
/// packed as f32 camera-to-card rows reports [SceneGraphError::Precision].
/// Texture compatibility and graph allocation are checked at attachment.
pub fn validate_scene_projection(
    camera: Camera,
    settings: RenderSettings,
    cards: &[Card<'_>],
) -> Result<(), SceneGraphError> {
    checked_projection(camera, settings, cards).map(|_| ())
}

/// Validate a projected scene without allocating graph resources or declaring textures.
///
/// Checks the projector count first, then the view and ordered card transforms
/// as in [validate_scene_projection]. The first invalid projector camera or
/// unrepresentable projector matrix returns [Error::Projector] with its card
/// index. An all-None list uses the same geometry checks as a local UV scene.
/// Texture descriptors and requested outputs are checked at attachment.
pub fn validate_projected_scene_projection(
    view: Camera,
    settings: RenderSettings,
    cards: &[Card<'_>],
    projectors: &[Option<Camera>],
) -> Result<(), SceneGraphError> {
    let projectors = projector_list(cards.len(), projectors)?;
    validate_scene_projection(view, settings, cards)?;
    if let Some(projectors) = projectors {
        projector_blocks(view, projectors)?;
    }
    Ok(())
}

struct SceneNode<'a, 'b> {
    camera: Camera,
    settings: RenderSettings,
    cards: &'a [Card<'b>],
    textures: &'a [TextureId],
    projectors: Option<&'a [Option<Camera>]>,
    color: bool,
    depth: bool,
}

impl SceneNode<'_, '_> {
    fn inputs(&self, graph: &RenderGraph) -> Result<(Vec<TextureId>, Vec<u8>), SceneGraphError> {
        if self.cards.len() != self.textures.len() {
            return Err(SceneGraphError::Scene(Error::TextureCount));
        }
        let projection = checked_projection(self.camera, self.settings, self.cards)?;
        let blocks = self
            .projectors
            .map(|projectors| projector_blocks(self.camera, projectors))
            .transpose()?;
        let ratio = f64::from(self.camera.focal_mm) / f64::from(self.camera.aperture_mm);
        let mut uniform = vec![
            (ratio * f64::from(self.settings.width)) as f32,
            self.camera.near_m,
            self.camera.far_m,
            self.cards.len() as f32,
        ];
        let mut reads = Vec::new();
        for ((card, &texture), rows) in self.cards.iter().zip(self.textures).zip(projection) {
            sampled(graph, texture, PixelFormat::Rgba8)?;
            let slot = reads.iter().position(|&t| t == texture).unwrap_or_else(|| {
                reads.push(texture);
                reads.len() - 1
            });
            for row in rows {
                uniform.extend(row);
            }
            uniform.extend([card.size_m[0], card.size_m[1], slot as f32, 0.]);
        }
        uniform.resize(4 + 4 * 16, 0.);
        if let Some(blocks) = blocks {
            uniform.extend(blocks.into_iter().flatten());
        }
        let parameters = uniform.into_iter().flat_map(f32::to_ne_bytes).collect();
        Ok((reads, parameters))
    }

    fn plane(
        &self,
        graph: &mut RenderGraph,
        reads: &[TextureId],
        parameters: &[u8],
        depth: bool,
    ) -> Result<TextureId, GraphError> {
        let width = self.settings.width;
        let height = self.settings.height;
        let (format, image) = if depth {
            ("r32float", depth_image(width, height)?)
        } else {
            ("rgba8unorm", color_image(width, height)?)
        };
        let count = reads.len();
        let projected = self.projectors.is_some();
        let shader = if projected {
            ShaderId::new(format!("fluxen.projected-cards.{format}.{count}.v1"))
        } else {
            ShaderId::new(format!("fluxen.cards.{format}.{count}.v2"))
        };
        graph.register_wgsl(
            shader.clone(),
            shader_source(count, format, depth, projected),
        )?;
        let output = graph.create_image(image)?;
        graph.add_compute_pass(ComputePass {
            label: if depth { "Scene depth" } else { "Scene color" }.into(),
            shader,
            reads: reads.to_vec(),
            writes: vec![output],
            parameters: parameters.to_vec(),
            workgroups: workgroups(width, height),
        })?;
        Ok(output)
    }
}

impl GraphNode for SceneNode<'_, '_> {
    type Output = SceneOutputs;
    type Error = SceneGraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        if !self.color && !self.depth {
            return Err(SceneGraphError::NoOutputs);
        }
        let (reads, parameters) = self.inputs(graph)?;
        let depth = self
            .depth
            .then(|| self.plane(graph, &reads, &parameters, true))
            .transpose()?;
        let color = self
            .color
            .then(|| self.plane(graph, &reads, &parameters, false))
            .transpose()?;
        Ok(SceneOutputs { color, depth })
    }
}

/// Append the requested color and depth planes to an existing render graph.
///
/// Supply one sampled 2D RGBA8 texture per ordered card. Textures may differ
/// in size and may repeat. A raw texture is assumed to be straight sRGB.
/// Semantic metadata, when present, must describe straight sRGB RGBA color.
/// The builder binds each distinct texture once in first-use order. Each
/// plane has its own 16×16 compute pass. Depth precedes color when both are
/// requested. The caller owns graph execution and any readback.
///
/// Returns an error without changing the graph for invalid inputs, missing
/// outputs, unrepresentable transforms or failed resource declarations.
pub fn add_scene_to_graph(
    graph: &mut RenderGraph,
    camera: Camera,
    settings: RenderSettings,
    cards: &[Card<'_>],
    textures: &[TextureId],
    color: bool,
    depth: bool,
) -> Result<SceneOutputs, SceneGraphError> {
    graph.attach(SceneNode {
        camera,
        settings,
        cards,
        textures,
        projectors: None,
        color,
        depth,
    })
}

/// Append a perspective scene with optional camera-projected textures.
///
/// Supply one optional projector per card. None keeps the local UV mapping.
/// Some maps the render-camera hit through a separate centered pinhole
/// camera, using the sampled texture width and square pixels. A hit outside
/// the projector's clip range or half-open source raster contributes no
/// color or depth. The projection does not test occlusion from the projector.
/// Positive alpha contributes view-camera depth, as in [add_scene_to_graph].
///
/// A projected pass carries 528 parameter bytes. An all-None list uses the
/// original shader and its 272-byte layout. Invalid projector counts or poses,
/// invalid graph inputs and attachment errors leave the graph unchanged.
#[allow(clippy::too_many_arguments)]
pub fn add_projected_scene_to_graph(
    graph: &mut RenderGraph,
    view: Camera,
    settings: RenderSettings,
    cards: &[Card<'_>],
    textures: &[TextureId],
    projectors: &[Option<Camera>],
    color: bool,
    depth: bool,
) -> Result<SceneOutputs, SceneGraphError> {
    let projectors = projector_list(cards.len(), projectors)?;
    graph.attach(SceneNode {
        camera: view,
        settings,
        cards,
        textures,
        projectors,
        color,
        depth,
    })
}

struct DepthDisplay {
    depth: TextureId,
    near_m: f32,
    far_m: f32,
}

impl GraphNode for DepthDisplay {
    type Output = TextureId;
    type Error = SceneGraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        if !geometry::valid_depth_limits(self.near_m, self.far_m) {
            return Err(SceneGraphError::DepthLimits);
        }
        let extent = sampled(graph, self.depth, PixelFormat::R32Float)?.extent;
        let shader = ShaderId::new("fluxen.depth-display.v1");
        graph.register_wgsl(shader.clone(), DEPTH_WGSL)?;
        let output = graph.create_image(color_image(extent.width, extent.height)?)?;
        graph.add_compute_pass(ComputePass {
            label: "Depth display".into(),
            shader,
            reads: vec![self.depth],
            writes: vec![output],
            parameters: [self.near_m, self.far_m, 0., 0.]
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect(),
            workgroups: workgroups(extent.width, extent.height),
        })?;
        Ok(output)
    }
}

/// Append an opaque grayscale RGBA8 display of a sampled R32Float depth plane.
///
/// Depth is in meters. Map the inclusive near limit to white and the far
/// limit to black, clamp outside the interval and display zero depth as
/// black. The limits must satisfy 0.001 ≤ near < far ≤ 100000 m. Returns
/// an error without changing the graph on invalid input or attachment failure.
pub fn add_depth_display_to_graph(
    graph: &mut RenderGraph,
    depth: TextureId,
    near_m: f32,
    far_m: f32,
) -> Result<TextureId, SceneGraphError> {
    graph.attach(DepthDisplay {
        depth,
        near_m,
        far_m,
    })
}
