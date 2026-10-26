//! Backend-neutral render graph and execution contracts for MotionForge.
//!
//! This crate contains no concrete GPU API. Backend implementations own physical resources and
//! interpret the immutable plans produced here.

use std::{
    collections::{BTreeSet, HashMap, HashSet},
    error::Error,
    fmt,
    hash::{Hash, Hasher},
};

pub mod trace;

pub use trace::{TraceBackend, TraceEncoder, TraceError, TraceEvent, TraceSubmission};

pub use motionforge_core::{
    AlphaMode, BufferDesc, BufferRange, BufferRangeError, BufferUsage, ColorMetadata, ColorSpace,
    DescriptorError, Extent, FrameDesc, ImageDesc, PixelFormat, ResourceDimension, Roi,
    TextureDesc, TextureUsage, TileGrid, TileGridError, TileWindow, Timestamp,
};

/// Static capabilities advertised by a concrete execution backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackendCapabilities {
    /// Resource dimensions that the backend can execute.
    pub dimensions: &'static [ResourceDimension],
    /// Pixel formats that the backend can execute.
    pub formats: &'static [PixelFormat],
    /// Maximum number of sampled resources in addition to the primary input.
    pub max_additional_sampled_resources: usize,
    /// Whether the backend accepts explicitly registered native shader sources.
    pub supports_native_shaders: bool,
}

impl BackendCapabilities {
    /// Returns whether a resource dimension is supported.
    pub fn supports_dimension(self, dimension: ResourceDimension) -> bool {
        self.dimensions.contains(&dimension)
    }

    /// Returns whether a pixel format is supported.
    pub fn supports_format(self, format: PixelFormat) -> bool {
        self.formats.contains(&format)
    }
}

/// A graph-local identifier for a logical texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureId(u32);

impl TextureId {
    /// Returns the stable numeric value of this graph-local identifier.
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// A graph-local identifier for a logical byte-addressable buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferId(u32);

impl BufferId {
    /// Returns the stable numeric value of this graph-local identifier.
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// A graph-local identifier for a logical pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PassId(u32);

impl PassId {
    /// Returns the stable numeric value of this graph-local identifier.
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// A stable identifier for a shader known to a backend.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ShaderId(String);

impl ShaderId {
    /// Creates a logical shader identifier.
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// Returns the logical shader identifier.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Access requested by a pass for a logical texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Access {
    /// The pass reads the resource without modifying it.
    Read,
    /// The pass writes the resource without relying on its previous contents.
    Write,
    /// The pass reads and modifies the resource.
    ReadWrite,
}

/// A backend-neutral compute pass declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputePass {
    /// Human-readable label for diagnostics.
    pub label: String,
    /// Shader entry identity.
    pub shader: ShaderId,
    /// Textures read by the pass.
    pub reads: Vec<TextureId>,
    /// Textures written by the pass.
    pub writes: Vec<TextureId>,
    /// Number of workgroups to dispatch.
    pub workgroups: [u32; 3],
    /// Backend-neutral uniform or push-constant payload for the pass.
    pub parameters: Vec<u8>,
}

/// A compute pass that combines sampled/storage textures with storage buffers.
///
/// Bindings use a stable ABI: input texture at slot 0, output texture at slot 1, storage
/// buffers starting at slot 2, and the optional uniform payload after the buffers. This keeps
/// mixed texture/statistics pipelines backend-neutral while allowing backends to specialize the
/// physical bind-group layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MixedComputePass {
    /// Human-readable label for diagnostics.
    pub label: String,
    /// Shader entry identity.
    pub shader: ShaderId,
    /// Textures read by the pass; the first is binding 0.
    pub reads: Vec<TextureId>,
    /// Textures written by the pass; the first is binding 1.
    pub writes: Vec<TextureId>,
    /// Storage-buffer bindings after the texture bindings.
    pub buffer_bindings: Vec<BufferBinding>,
    /// Buffers read by the pass.
    pub buffer_reads: Vec<BufferId>,
    /// Buffers written by the pass.
    pub buffer_writes: Vec<BufferId>,
    /// Number of workgroups to dispatch.
    pub workgroups: [u32; 3],
    /// Backend-neutral uniform payload after texture and storage bindings.
    pub parameters: Vec<u8>,
}

/// A storage-buffer binding declared by a buffer compute pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferBinding {
    /// Shader binding slot.
    pub slot: u32,
    /// Logical buffer resource bound at the slot.
    pub buffer: BufferId,
    /// Access mode required by the shader.
    pub access: Access,
    /// Optional subrange bound to the shader.
    pub range: Option<BufferRange>,
}

impl BufferBinding {
    /// Creates a storage-buffer binding with an optional whole-buffer range.
    pub const fn storage(slot: u32, buffer: BufferId, access: Access) -> Self {
        Self {
            slot,
            buffer,
            access,
            range: None,
        }
    }

    /// Restricts this binding to a validated byte range at graph construction time.
    pub const fn with_range(mut self, range: BufferRange) -> Self {
        self.range = Some(range);
        self
    }
}

/// A compute pass whose resources are logical storage buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferComputePass {
    /// Human-readable label for diagnostics.
    pub label: String,
    /// Shader entry identity.
    pub shader: ShaderId,
    /// Buffers read by the pass.
    pub reads: Vec<BufferId>,
    /// Buffers written by the pass.
    pub writes: Vec<BufferId>,
    /// Storage-buffer binding ABI used by the shader.
    pub bindings: Vec<BufferBinding>,
    /// Number of workgroups to dispatch.
    pub workgroups: [u32; 3],
    /// Backend-neutral uniform or push-constant payload for the pass.
    pub parameters: Vec<u8>,
}

/// A neutral operation in a render plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pass {
    /// Uploads tightly packed bytes into a logical texture.
    Upload {
        /// Destination texture.
        texture: TextureId,
        /// Packed source bytes.
        data: Vec<u8>,
    },
    /// Uploads tightly packed bytes into a logical buffer.
    BufferUpload {
        /// Destination buffer.
        buffer: BufferId,
        /// Source bytes.
        data: Vec<u8>,
    },
    /// A compute dispatch.
    Compute(ComputePass),
    /// A compute dispatch combining textures, storage buffers, and uniform parameters.
    MixedCompute(MixedComputePass),
    /// A storage-buffer compute dispatch.
    BufferCompute(BufferComputePass),
}

/// A graph-local logical texture declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureResource {
    /// Graph-local resource identifier.
    pub id: TextureId,
    /// Resource descriptor requested by the graph.
    pub desc: TextureDesc,
    /// Whether the resource is supplied by the caller rather than allocated by the graph.
    pub external: bool,
    /// Optional semantic image metadata propagated with the logical resource.
    pub image: Option<ImageDesc>,
}

/// A graph-local logical buffer declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferResource {
    /// Graph-local resource identifier.
    pub id: BufferId,
    /// Resource descriptor requested by the graph.
    pub desc: BufferDesc,
    /// Whether the resource is supplied by the caller rather than allocated by the graph.
    pub external: bool,
}

/// An immutable validated execution plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderPlan {
    textures: Vec<TextureResource>,
    buffers: Vec<BufferResource>,
    passes: Vec<Pass>,
    shader_sources: Vec<(ShaderId, String)>,
    history_textures: Vec<TextureId>,
}

impl RenderPlan {
    /// Returns all logical textures in declaration order.
    pub fn textures(&self) -> &[TextureResource] {
        &self.textures
    }

    /// Returns all logical buffers in declaration order.
    pub fn buffers(&self) -> &[BufferResource] {
        &self.buffers
    }

    /// Returns all passes in execution order.
    pub fn passes(&self) -> &[Pass] {
        &self.passes
    }

    /// Returns storage-buffer compute passes in plan order.
    pub fn buffer_passes(&self) -> Vec<&BufferComputePass> {
        self.passes
            .iter()
            .filter_map(|pass| match pass {
                Pass::BufferCompute(pass) => Some(pass),
                Pass::Upload { .. } | Pass::BufferUpload { .. } | Pass::Compute(_) => None,
                Pass::MixedCompute(_) => None,
            })
            .collect()
    }

    /// Returns the WGSL source registered for a logical shader, if present.
    pub fn shader_source(&self, shader: &ShaderId) -> Option<&str> {
        self.shader_sources
            .iter()
            .find(|(id, _)| id == shader)
            .map(|(_, source)| source.as_str())
    }

    /// Iterates over shader sources embedded in this plan.
    pub fn shader_sources(&self) -> impl Iterator<Item = (&ShaderId, &str)> {
        self.shader_sources
            .iter()
            .map(|(shader, source)| (shader, source.as_str()))
    }

    /// Returns logical resources backed by persistent temporal history bindings.
    pub fn history_textures(&self) -> &[TextureId] {
        &self.history_textures
    }

    /// Takes host upload payloads after execution so a streaming host can reuse their capacity.
    ///
    /// Callers must invoke this only after the backend has encoded the plan. The backend has
    /// already copied upload data into its command queue at that point.
    pub fn take_upload_buffers(&mut self) -> Vec<Vec<u8>> {
        self.passes
            .iter_mut()
            .filter_map(|pass| match pass {
                Pass::Upload { data, .. } if !data.is_empty() => Some(std::mem::take(data)),
                Pass::BufferUpload { data, .. } if !data.is_empty() => Some(std::mem::take(data)),
                Pass::Compute(_) | Pass::MixedCompute(_) | Pass::BufferCompute(_) => None,
                Pass::Upload { .. } => None,
                Pass::BufferUpload { .. } => None,
            })
            .collect()
    }

    /// Replaces one upload payload while retaining the validated graph topology.
    ///
    /// The previous payload is returned so streaming hosts can recycle its allocation. The
    /// replacement must have the same packed size as the declared destination texture.
    pub fn replace_upload(
        &mut self,
        texture: TextureId,
        data: Vec<u8>,
    ) -> Result<Vec<u8>, GraphError> {
        let expected = self
            .textures
            .iter()
            .find(|resource| resource.id == texture)
            .ok_or(GraphError::UnknownTexture { texture })?
            .desc
            .byte_size()
            .ok_or(GraphError::UploadTooLarge { texture })?;
        if data.len() != expected {
            return Err(GraphError::UploadLength {
                texture,
                expected,
                actual: data.len(),
            });
        }
        for pass in &mut self.passes {
            if let Pass::Upload {
                texture: upload_texture,
                data: payload,
            } = pass
                && *upload_texture == texture
            {
                return Ok(std::mem::replace(payload, data));
            }
        }
        Err(GraphError::MissingUpload { texture })
    }

    /// Returns whether a logical resource is a persistent history input.
    pub fn is_history_texture(&self, texture: TextureId) -> bool {
        self.history_textures.contains(&texture)
    }

    /// Returns adjacent, conservative candidates for pointwise pass fusion.
    ///
    /// Only built-in pure pointwise shaders are reported. Custom WGSL and passes with auxiliary
    /// sampled resources remain barriers because their side effects and binding semantics are not
    /// known to the neutral optimizer.
    pub fn pointwise_fusion_candidates(&self) -> Vec<FusionCandidate> {
        self.passes
            .windows(2)
            .enumerate()
            .filter_map(|(index, passes)| {
                let (Pass::Compute(first), Pass::Compute(second)) = (&passes[0], &passes[1]) else {
                    return None;
                };
                let first_output = *first.writes.first()?;
                let second_input = *second.reads.first()?;
                if first.writes.len() != 1
                    || second.reads.len() != 1
                    || first_output != second_input
                    || !is_pure_pointwise_shader(first.shader.as_str())
                    || !is_pure_pointwise_shader(second.shader.as_str())
                {
                    return None;
                }
                Some(FusionCandidate {
                    first: PassId(index as u32),
                    second: PassId(index as u32 + 1),
                })
            })
            .collect()
    }

    /// Fuses the typed exposure-then-gamma operation when it is safe to do so.
    ///
    /// This is an executable optimization: the returned plan contains a generated WGSL module,
    /// one dispatch instead of two, and no dependency on the intermediate texture contents.
    /// Unknown shaders and custom WGSL remain barriers by design.
    pub fn fuse_pointwise(&mut self) -> FusionReport {
        let mut fused = 0;
        let mut index = 0;
        while index + 1 < self.passes.len() {
            let candidate = match (&self.passes[index], &self.passes[index + 1]) {
                (Pass::Compute(first), Pass::Compute(second))
                    if first.shader.as_str() == "motionforge.exposure"
                        && second.shader.as_str() == "motionforge.gamma"
                        && first.writes.len() == 1
                        && second.reads.len() == 1
                        && second.reads[0] == first.writes[0]
                        && first.parameters.len() == 16
                        && second.parameters.len() == 16
                        && first.reads.len() == 1
                        && second.writes.len() == 1
                        && first.workgroups == second.workgroups =>
                {
                    Some((first.clone(), second.clone()))
                }
                _ => None,
            };
            let Some((first, second)) = candidate else {
                index += 1;
                continue;
            };

            let shader = ShaderId::new("motionforge.fused.exposure-gamma");
            if !self.shader_sources.iter().any(|(id, _)| id == &shader) {
                self.shader_sources
                    .push((shader.clone(), FUSED_EXPOSURE_GAMMA_WGSL.to_owned()));
            }
            let mut parameters = first.parameters;
            parameters.extend(second.parameters);
            self.passes[index] = Pass::Compute(ComputePass {
                label: format!("{} + {}", first.label, second.label),
                shader,
                reads: first.reads,
                writes: second.writes,
                workgroups: first.workgroups,
                parameters,
            });
            self.passes.remove(index + 1);
            fused += 1;
        }
        FusionReport {
            fused_passes: fused,
        }
    }

    /// Lowers a full-frame plan into the deterministic tile windows selected for one output.
    ///
    /// This method only produces the backend-neutral schedule. A backend may execute it when its
    /// shader declares the tile-coordinate ABI; it must not blindly replay a full-frame shader for
    /// every window because that would overlap writes and change results.
    pub fn lower_tiles(
        &self,
        output: TextureId,
        grid: TileGrid,
        roi: Roi,
    ) -> Result<TileExecutionPlan, TileLoweringError> {
        let resource = self
            .textures
            .iter()
            .find(|resource| resource.id == output)
            .ok_or(TileLoweringError::UnknownTexture { texture: output })?;
        if resource.desc.extent != grid.extent {
            return Err(TileLoweringError::ExtentMismatch {
                expected: resource.desc.extent,
                actual: grid.extent,
            });
        }
        let windows = grid.windows_for_roi(roi).map_err(TileLoweringError::Grid)?;
        Ok(TileExecutionPlan {
            output,
            grid,
            windows,
            pass_count: self.passes.len(),
        })
    }

    /// Removes passes that cannot contribute to the requested logical output.
    ///
    /// The optimizer preserves pass order, resource descriptors, shader sources, and all
    /// dependencies of the selected output. Backends can execute the returned plan without
    /// knowing whether optimization was applied.
    pub fn optimize_for(
        mut self,
        output: TextureId,
    ) -> Result<(Self, OptimizationReport), GraphError> {
        if !self.textures.iter().any(|resource| resource.id == output) {
            return Err(GraphError::UnknownTexture { texture: output });
        }
        let output_resource = self
            .textures
            .iter()
            .find(|resource| resource.id == output)
            .expect("output existence was checked");
        if !output_resource.external
            && !self.passes.iter().any(|pass| match pass {
                Pass::Upload { texture, .. } => *texture == output,
                Pass::Compute(compute) => compute.writes.contains(&output),
                Pass::BufferUpload { .. } | Pass::MixedCompute(_) | Pass::BufferCompute(_) => false,
            })
        {
            return Err(GraphError::OutputNotProduced { texture: output });
        }

        let mut live = HashSet::from([output]);
        let mut keep = vec![false; self.passes.len()];
        for (index, pass) in self.passes.iter().enumerate().rev() {
            match pass {
                Pass::Upload { texture, .. } => {
                    if live.contains(texture) {
                        keep[index] = true;
                    }
                }
                Pass::Compute(compute) => {
                    if compute.writes.iter().any(|texture| live.contains(texture)) {
                        keep[index] = true;
                        for texture in &compute.writes {
                            live.remove(texture);
                        }
                        live.extend(compute.reads.iter().copied());
                    }
                }
                Pass::BufferUpload { .. } | Pass::MixedCompute(_) | Pass::BufferCompute(_) => {}
            }
        }

        let original_passes = self.passes.len();
        self.passes = self
            .passes
            .into_iter()
            .enumerate()
            .filter_map(|(index, pass)| keep[index].then_some(pass))
            .collect();
        Ok((
            self,
            OptimizationReport {
                original_passes,
                retained_passes: original_passes - (keep.iter().filter(|value| !**value).count()),
            },
        ))
    }

    /// Computes a stable process-local cache key for this plan and backend capability set.
    ///
    /// The key changes when resource descriptors, semantic metadata, upload sizes, pass
    /// parameters, shader identities or sources, and advertised backend capabilities change.
    /// Per-frame upload contents are deliberately excluded so a reusable plan cache does not
    /// miss on every frame. The key is a cache index, not a cryptographic digest or a
    /// cross-process serialization format.
    pub fn cache_key(&self, capabilities: BackendCapabilities) -> u64 {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        capabilities.dimensions.hash(&mut hasher);
        capabilities.formats.hash(&mut hasher);
        capabilities
            .max_additional_sampled_resources
            .hash(&mut hasher);
        capabilities.supports_native_shaders.hash(&mut hasher);
        for resource in &self.textures {
            resource.id.hash(&mut hasher);
            resource.desc.hash(&mut hasher);
            resource.external.hash(&mut hasher);
            hash_image(resource.image.as_ref(), &mut hasher);
        }
        for resource in &self.buffers {
            resource.id.hash(&mut hasher);
            resource.desc.hash(&mut hasher);
            resource.external.hash(&mut hasher);
        }
        for pass in &self.passes {
            match pass {
                Pass::Upload { texture, data } => {
                    0_u8.hash(&mut hasher);
                    texture.hash(&mut hasher);
                    data.len().hash(&mut hasher);
                }
                Pass::Compute(compute) => {
                    1_u8.hash(&mut hasher);
                    compute.label.hash(&mut hasher);
                    compute.shader.hash(&mut hasher);
                    compute.reads.hash(&mut hasher);
                    compute.writes.hash(&mut hasher);
                    compute.workgroups.hash(&mut hasher);
                    compute.parameters.hash(&mut hasher);
                }
                Pass::MixedCompute(compute) => {
                    4_u8.hash(&mut hasher);
                    compute.label.hash(&mut hasher);
                    compute.shader.hash(&mut hasher);
                    compute.reads.hash(&mut hasher);
                    compute.writes.hash(&mut hasher);
                    compute.buffer_bindings.hash(&mut hasher);
                    compute.buffer_reads.hash(&mut hasher);
                    compute.buffer_writes.hash(&mut hasher);
                    compute.workgroups.hash(&mut hasher);
                    compute.parameters.hash(&mut hasher);
                }
                Pass::BufferUpload { buffer, data } => {
                    2_u8.hash(&mut hasher);
                    buffer.hash(&mut hasher);
                    data.len().hash(&mut hasher);
                }
                Pass::BufferCompute(compute) => {
                    3_u8.hash(&mut hasher);
                    compute.label.hash(&mut hasher);
                    compute.shader.hash(&mut hasher);
                    compute.reads.hash(&mut hasher);
                    compute.writes.hash(&mut hasher);
                    compute.bindings.hash(&mut hasher);
                    compute.workgroups.hash(&mut hasher);
                    compute.parameters.hash(&mut hasher);
                }
            }
        }
        self.shader_sources.hash(&mut hasher);
        self.history_textures.hash(&mut hasher);
        hasher.finish()
    }
}

fn is_pure_pointwise_shader(shader: &str) -> bool {
    matches!(
        shader,
        "motionforge.levels"
            | "motionforge.exposure"
            | "motionforge.brightness-contrast"
            | "motionforge.gamma"
            | "motionforge.white-balance"
            | "motionforge.lift-gamma-gain"
            | "motionforge.saturation"
            | "motionforge.vibrance"
            | "motionforge.hue-rotate"
            | "motionforge.color-grade"
            | "motionforge.deflicker"
    )
}

const FUSED_EXPOSURE_GAMMA_WGSL: &str = r#"
struct Params { exposure: vec4<f32>, gamma: vec4<f32>, };
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(input_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let pixel = textureLoad(input_texture, vec2<i32>(id.xy), 0);
    let exposed = max(pixel.rgb * pow(2.0, params.exposure.x), vec3<f32>(0.0));
    let corrected = pow(exposed, vec3<f32>(1.0 / params.gamma.x));
    textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(corrected, pixel.a));
}
"#;

/// Summary of dead-pass elimination performed for one graph output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptimizationReport {
    /// Number of passes before optimization.
    pub original_passes: usize,
    /// Number of passes retained for the selected output.
    pub retained_passes: usize,
}

/// A pair of adjacent built-in pointwise passes that may be fused by a backend optimizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FusionCandidate {
    /// Earlier pass in the immutable plan.
    pub first: PassId,
    /// Later pass consuming the earlier pass output.
    pub second: PassId,
}

/// Summary of executable pointwise fusion performed on a render plan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FusionReport {
    /// Number of adjacent pass pairs replaced by fused dispatches.
    pub fused_passes: usize,
}

/// A backend-neutral lowered tile schedule for one render-plan output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileExecutionPlan {
    output: TextureId,
    grid: TileGrid,
    windows: Vec<TileWindow>,
    pass_count: usize,
}

impl TileExecutionPlan {
    /// Returns the logical output resource lowered by this schedule.
    pub const fn output(&self) -> TextureId {
        self.output
    }

    /// Returns the source tile grid used by the lowering.
    pub const fn grid(&self) -> TileGrid {
        self.grid
    }

    /// Returns selected windows in deterministic row-major order.
    pub fn windows(&self) -> &[TileWindow] {
        &self.windows
    }

    /// Returns the number of passes a tile-aware backend must lower per window.
    pub const fn pass_count(&self) -> usize {
        self.pass_count
    }
}

/// Errors returned while lowering a render plan into tile windows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TileLoweringError {
    /// The requested output does not belong to the plan.
    UnknownTexture { texture: TextureId },
    /// The tile grid and logical resource describe different extents.
    ExtentMismatch { expected: Extent, actual: Extent },
    /// The tile grid rejected the requested ROI.
    Grid(TileGridError),
}

impl fmt::Display for TileLoweringError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownTexture { texture } => {
                write!(formatter, "unknown tile output {texture:?}")
            }
            Self::ExtentMismatch { expected, actual } => write!(
                formatter,
                "tile extent {actual:?} does not match resource extent {expected:?}"
            ),
            Self::Grid(error) => write!(formatter, "invalid tile grid: {error}"),
        }
    }
}

impl Error for TileLoweringError {}

fn hash_image<H: Hasher>(image: Option<&ImageDesc>, hasher: &mut H) {
    match image {
        None => 0_u8.hash(hasher),
        Some(image) => {
            1_u8.hash(hasher);
            image.texture.hash(hasher);
            image.kind.hash(hasher);
            image.color.hash(hasher);
            image.channels.hash(hasher);
        }
    }
}

/// A mutable builder for graph-local resources and passes.
#[derive(Default)]
pub struct RenderGraph {
    textures: Vec<TextureResource>,
    buffers: Vec<BufferResource>,
    passes: Vec<Pass>,
    shader_sources: Vec<(ShaderId, String)>,
    history_textures: Vec<TextureId>,
}

impl RenderGraph {
    /// Creates an empty graph.
    pub const fn new() -> Self {
        Self {
            textures: Vec::new(),
            buffers: Vec::new(),
            passes: Vec::new(),
            shader_sources: Vec::new(),
            history_textures: Vec::new(),
        }
    }

    /// Declares a transient logical texture.
    pub fn create_texture(&mut self, desc: TextureDesc) -> Result<TextureId, GraphError> {
        desc.validate().map_err(GraphError::InvalidDescriptor)?;
        let id = TextureId(self.textures.len() as u32);
        self.textures.push(TextureResource {
            id,
            desc,
            external: false,
            image: None,
        });
        Ok(id)
    }

    /// Imports a caller-owned logical texture into the graph.
    pub fn import_texture(&mut self, desc: TextureDesc) -> Result<TextureId, GraphError> {
        desc.validate().map_err(GraphError::InvalidDescriptor)?;
        let id = TextureId(self.textures.len() as u32);
        self.textures.push(TextureResource {
            id,
            desc,
            external: true,
            image: None,
        });
        Ok(id)
    }

    /// Imports a logical texture resolved from a persistent temporal history binding.
    pub fn import_history_texture(&mut self, desc: TextureDesc) -> Result<TextureId, GraphError> {
        desc.validate().map_err(GraphError::InvalidDescriptor)?;
        let id = TextureId(self.textures.len() as u32);
        self.textures.push(TextureResource {
            id,
            desc,
            external: true,
            image: None,
        });
        self.history_textures.push(id);
        Ok(id)
    }

    /// Declares a transient texture together with semantic image metadata.
    pub fn create_image(&mut self, image: ImageDesc) -> Result<TextureId, GraphError> {
        image
            .texture
            .validate()
            .map_err(GraphError::InvalidDescriptor)?;
        let id = TextureId(self.textures.len() as u32);
        self.textures.push(TextureResource {
            id,
            desc: image.texture,
            external: false,
            image: Some(image),
        });
        Ok(id)
    }

    /// Imports a caller-owned texture together with semantic image metadata.
    pub fn import_image(&mut self, image: ImageDesc) -> Result<TextureId, GraphError> {
        image
            .texture
            .validate()
            .map_err(GraphError::InvalidDescriptor)?;
        let id = TextureId(self.textures.len() as u32);
        self.textures.push(TextureResource {
            id,
            desc: image.texture,
            external: true,
            image: Some(image),
        });
        Ok(id)
    }

    /// Declares a transient logical buffer.
    pub fn create_buffer(&mut self, desc: BufferDesc) -> Result<BufferId, GraphError> {
        desc.validate().map_err(GraphError::InvalidDescriptor)?;
        let id = BufferId(self.buffers.len() as u32);
        self.buffers.push(BufferResource {
            id,
            desc,
            external: false,
        });
        Ok(id)
    }

    /// Imports a caller-owned logical buffer into the graph.
    pub fn import_buffer(&mut self, desc: BufferDesc) -> Result<BufferId, GraphError> {
        desc.validate().map_err(GraphError::InvalidDescriptor)?;
        let id = BufferId(self.buffers.len() as u32);
        self.buffers.push(BufferResource {
            id,
            desc,
            external: true,
        });
        Ok(id)
    }

    /// Returns the descriptor of a declared logical buffer.
    pub fn buffer_desc(&self, buffer: BufferId) -> Option<BufferDesc> {
        self.buffers
            .get(buffer.0 as usize)
            .filter(|resource| resource.id == buffer)
            .map(|resource| resource.desc)
    }

    /// Returns the descriptor of a declared logical texture.
    pub fn texture_desc(&self, texture: TextureId) -> Option<TextureDesc> {
        self.textures
            .get(texture.0 as usize)
            .filter(|resource| resource.id == texture)
            .map(|resource| resource.desc)
    }

    /// Returns semantic image metadata for a resource when it was declared with `create_image`
    /// or `import_image`.
    pub fn image_desc(&self, texture: TextureId) -> Option<&ImageDesc> {
        self.textures
            .get(texture.0 as usize)
            .filter(|resource| resource.id == texture)
            .and_then(|resource| resource.image.as_ref())
    }

    /// Adds a compute pass after checking all referenced resources and dispatch dimensions.
    pub fn add_compute_pass(&mut self, pass: ComputePass) -> Result<PassId, GraphError> {
        if pass.workgroups.contains(&0) {
            return Err(GraphError::ZeroDispatch { label: pass.label });
        }

        for texture in pass.reads.iter().chain(pass.writes.iter()) {
            if !self.has_texture(*texture) {
                return Err(GraphError::UnknownTexture { texture: *texture });
            }
        }

        for texture in &pass.reads {
            let resource = self.texture_resource(*texture).expect("validated texture");
            if !resource.desc.usage.contains(TextureUsage::SAMPLED) {
                return Err(GraphError::MissingTextureUsage {
                    texture: *texture,
                    required: TextureUsage::SAMPLED,
                });
            }
        }
        for texture in &pass.writes {
            if self.history_textures.contains(texture) {
                return Err(GraphError::HistoryWrite { texture: *texture });
            }
            let resource = self.texture_resource(*texture).expect("validated texture");
            if !resource.desc.usage.contains(TextureUsage::STORAGE) {
                return Err(GraphError::MissingTextureUsage {
                    texture: *texture,
                    required: TextureUsage::STORAGE,
                });
            }
        }

        if pass
            .writes
            .iter()
            .any(|texture| pass.reads.contains(texture))
        {
            return Err(GraphError::ReadWriteAlias { label: pass.label });
        }

        let id = PassId(self.passes.len() as u32);
        self.passes.push(Pass::Compute(pass));
        Ok(id)
    }

    /// Adds a storage-buffer compute pass after validating resources and binding metadata.
    pub fn add_buffer_compute_pass(
        &mut self,
        pass: BufferComputePass,
    ) -> Result<PassId, GraphError> {
        if pass.workgroups.contains(&0) {
            return Err(GraphError::ZeroDispatch { label: pass.label });
        }

        for buffer in pass.reads.iter().chain(pass.writes.iter()) {
            if !self.has_buffer(*buffer) {
                return Err(GraphError::UnknownBuffer { buffer: *buffer });
            }
        }
        if pass.writes.iter().any(|buffer| pass.reads.contains(buffer)) {
            return Err(GraphError::ReadWriteBufferAlias { label: pass.label });
        }

        let mut slots = HashSet::new();
        for binding in &pass.bindings {
            if !slots.insert(binding.slot) {
                return Err(GraphError::DuplicateBindingSlot {
                    label: pass.label,
                    slot: binding.slot,
                });
            }
            if !self.has_buffer(binding.buffer) {
                return Err(GraphError::UnknownBuffer {
                    buffer: binding.buffer,
                });
            }
            let resource = self
                .buffer_resource(binding.buffer)
                .expect("validated buffer");
            if !resource.desc.usage.contains(BufferUsage::STORAGE) {
                return Err(GraphError::MissingBufferUsage {
                    buffer: binding.buffer,
                    required: BufferUsage::STORAGE,
                });
            }
            if let Some(range) = binding.range {
                range
                    .validate(resource.desc)
                    .map_err(GraphError::InvalidBufferRange)?;
            }
            let declared = match binding.access {
                Access::Read => pass.reads.contains(&binding.buffer),
                Access::Write => pass.writes.contains(&binding.buffer),
                Access::ReadWrite => {
                    pass.reads.contains(&binding.buffer) && pass.writes.contains(&binding.buffer)
                }
            };
            if !declared {
                return Err(GraphError::BindingAccessMismatch {
                    label: pass.label,
                    buffer: binding.buffer,
                    access: binding.access,
                });
            }
        }

        let id = PassId(self.passes.len() as u32);
        self.passes.push(Pass::BufferCompute(pass));
        Ok(id)
    }

    /// Adds a mixed texture/storage-buffer compute pass after validating every binding.
    pub fn add_mixed_compute_pass(&mut self, pass: MixedComputePass) -> Result<PassId, GraphError> {
        if pass.workgroups.contains(&0) {
            return Err(GraphError::ZeroDispatch { label: pass.label });
        }
        if pass.reads.len() > 1 || pass.writes.len() > 1 {
            return Err(GraphError::MixedTextureArity { label: pass.label });
        }
        for texture in pass.reads.iter().chain(pass.writes.iter()) {
            if !self.has_texture(*texture) {
                return Err(GraphError::UnknownTexture { texture: *texture });
            }
        }
        for texture in &pass.reads {
            let resource = self.texture_resource(*texture).expect("validated texture");
            if !resource.desc.usage.contains(TextureUsage::SAMPLED) {
                return Err(GraphError::MissingTextureUsage {
                    texture: *texture,
                    required: TextureUsage::SAMPLED,
                });
            }
        }
        for texture in &pass.writes {
            if self.history_textures.contains(texture) {
                return Err(GraphError::HistoryWrite { texture: *texture });
            }
            let resource = self.texture_resource(*texture).expect("validated texture");
            if !resource.desc.usage.contains(TextureUsage::STORAGE) {
                return Err(GraphError::MissingTextureUsage {
                    texture: *texture,
                    required: TextureUsage::STORAGE,
                });
            }
        }
        if pass
            .reads
            .iter()
            .any(|texture| pass.writes.contains(texture))
        {
            return Err(GraphError::ReadWriteAlias { label: pass.label });
        }
        let mut slots = HashSet::new();
        for binding in &pass.buffer_bindings {
            if !slots.insert(binding.slot) {
                return Err(GraphError::DuplicateBindingSlot {
                    label: pass.label,
                    slot: binding.slot,
                });
            }
            if !self.has_buffer(binding.buffer) {
                return Err(GraphError::UnknownBuffer {
                    buffer: binding.buffer,
                });
            }
            let resource = self
                .buffer_resource(binding.buffer)
                .expect("validated buffer");
            if !resource.desc.usage.contains(BufferUsage::STORAGE) {
                return Err(GraphError::MissingBufferUsage {
                    buffer: binding.buffer,
                    required: BufferUsage::STORAGE,
                });
            }
            if let Some(range) = binding.range {
                range
                    .validate(resource.desc)
                    .map_err(GraphError::InvalidBufferRange)?;
            }
            let declared = match binding.access {
                Access::Read => pass.buffer_reads.contains(&binding.buffer),
                Access::Write => pass.buffer_writes.contains(&binding.buffer),
                Access::ReadWrite => {
                    pass.buffer_reads.contains(&binding.buffer)
                        && pass.buffer_writes.contains(&binding.buffer)
                }
            };
            if !declared {
                return Err(GraphError::BindingAccessMismatch {
                    label: pass.label,
                    buffer: binding.buffer,
                    access: binding.access,
                });
            }
        }
        let expected_slot = (pass.reads.len() + pass.writes.len()) as u32;
        if pass
            .buffer_bindings
            .iter()
            .enumerate()
            .any(|(index, binding)| binding.slot != expected_slot + index as u32)
        {
            return Err(GraphError::NonSequentialBindingSlot { label: pass.label });
        }
        let id = PassId(self.passes.len() as u32);
        self.passes.push(Pass::MixedCompute(pass));
        Ok(id)
    }

    /// Registers portable WGSL for a logical shader used by a compute pass.
    pub fn register_wgsl(
        &mut self,
        shader: ShaderId,
        source: impl Into<String>,
    ) -> Result<(), GraphError> {
        let source = source.into();
        if let Some((_, existing)) = self.shader_sources.iter().find(|(id, _)| id == &shader) {
            if existing != &source {
                return Err(GraphError::ShaderSourceConflict { shader });
            }
            return Ok(());
        }
        self.shader_sources.push((shader, source));
        Ok(())
    }

    /// Adds an explicit tightly packed upload operation for an RGBA8 texture.
    pub fn add_upload(&mut self, texture: TextureId, data: Vec<u8>) -> Result<PassId, GraphError> {
        let resource = self
            .textures
            .get(texture.0 as usize)
            .filter(|resource| resource.id == texture)
            .ok_or(GraphError::UnknownTexture { texture })?;
        if !resource.desc.usage.contains(TextureUsage::COPY_DST) {
            return Err(GraphError::MissingTextureUsage {
                texture,
                required: TextureUsage::COPY_DST,
            });
        }
        let expected = resource
            .desc
            .extent
            .element_count()
            .and_then(|pixels| pixels.checked_mul(resource.desc.format.bytes_per_texel()))
            .ok_or(GraphError::UploadTooLarge { texture })?;
        if data.len() != expected {
            return Err(GraphError::UploadLength {
                texture,
                expected,
                actual: data.len(),
            });
        }

        let id = PassId(self.passes.len() as u32);
        self.passes.push(Pass::Upload { texture, data });
        Ok(id)
    }

    /// Adds a tightly packed upload operation for a logical buffer.
    pub fn add_buffer_upload(
        &mut self,
        buffer: BufferId,
        data: Vec<u8>,
    ) -> Result<PassId, GraphError> {
        let resource = self
            .buffers
            .get(buffer.0 as usize)
            .filter(|resource| resource.id == buffer)
            .ok_or(GraphError::UnknownBuffer { buffer })?;
        if !resource.desc.usage.contains(BufferUsage::COPY_DST) {
            return Err(GraphError::MissingBufferUsage {
                buffer,
                required: BufferUsage::COPY_DST,
            });
        }
        let expected = usize::try_from(resource.desc.size)
            .map_err(|_| GraphError::BufferUploadTooLarge { buffer })?;
        if data.len() != expected {
            return Err(GraphError::BufferUploadLength {
                buffer,
                expected,
                actual: data.len(),
            });
        }
        let id = PassId(self.passes.len() as u32);
        self.passes.push(Pass::BufferUpload { buffer, data });
        Ok(id)
    }

    /// Validates and freezes the graph into an immutable render plan.
    pub fn finish(self) -> Result<RenderPlan, GraphError> {
        let mut writers = HashMap::<TextureId, Vec<usize>>::new();
        let mut buffer_writers = HashMap::<BufferId, Vec<usize>>::new();
        for (index, pass) in self.passes.iter().enumerate() {
            match pass {
                Pass::Upload { texture, .. } => {
                    writers.entry(*texture).or_default().push(index);
                }
                Pass::BufferUpload { buffer, .. } => {
                    buffer_writers.entry(*buffer).or_default().push(index);
                }
                Pass::Compute(compute) => {
                    for texture in &compute.writes {
                        writers.entry(*texture).or_default().push(index);
                    }
                }
                Pass::MixedCompute(compute) => {
                    for texture in &compute.writes {
                        writers.entry(*texture).or_default().push(index);
                    }
                    for buffer in &compute.buffer_writes {
                        buffer_writers.entry(*buffer).or_default().push(index);
                    }
                }
                Pass::BufferCompute(compute) => {
                    for buffer in &compute.writes {
                        buffer_writers.entry(*buffer).or_default().push(index);
                    }
                }
            }
        }

        let mut edges = vec![HashSet::<usize>::new(); self.passes.len()];
        let mut add_edge = |from: usize, to: usize| {
            if from != to && edges[from].insert(to) {
                // The indegree is calculated after all edges are known.
            }
        };
        for (texture, texture_writers) in &writers {
            for pair in texture_writers.windows(2) {
                add_edge(pair[0], pair[1]);
            }
            for (index, pass) in self.passes.iter().enumerate() {
                if !pass_reads(pass, *texture) {
                    continue;
                }
                let writer = texture_writers
                    .iter()
                    .rev()
                    .find(|writer| **writer < index)
                    .or_else(|| texture_writers.first())
                    .copied();
                if let Some(writer) = writer {
                    add_edge(writer, index);
                } else if !self
                    .textures
                    .get(texture.0 as usize)
                    .is_some_and(|resource| resource.external)
                {
                    return Err(GraphError::ReadBeforeWrite { texture: *texture });
                }
            }
        }
        for (buffer, resource_writers) in &buffer_writers {
            for pair in resource_writers.windows(2) {
                add_edge(pair[0], pair[1]);
            }
            for (index, pass) in self.passes.iter().enumerate() {
                if !pass_reads_buffer(pass, *buffer) {
                    continue;
                }
                let writer = resource_writers
                    .iter()
                    .rev()
                    .find(|writer| **writer < index)
                    .or_else(|| resource_writers.first())
                    .copied();
                if let Some(writer) = writer {
                    add_edge(writer, index);
                } else if !self
                    .buffers
                    .get(buffer.0 as usize)
                    .is_some_and(|resource| resource.external)
                {
                    return Err(GraphError::ReadBeforeWriteBuffer { buffer: *buffer });
                }
            }
        }
        for pass in &self.passes {
            match pass {
                Pass::Compute(compute) => {
                    for texture in &compute.reads {
                        let imported = self
                            .textures
                            .get(texture.0 as usize)
                            .is_some_and(|resource| resource.external);
                        if !imported && !writers.contains_key(texture) {
                            return Err(GraphError::ReadBeforeWrite { texture: *texture });
                        }
                    }
                }
                Pass::MixedCompute(compute) => {
                    for texture in &compute.reads {
                        let imported = self
                            .textures
                            .get(texture.0 as usize)
                            .is_some_and(|resource| resource.external);
                        if !imported && !writers.contains_key(texture) {
                            return Err(GraphError::ReadBeforeWrite { texture: *texture });
                        }
                    }
                    for buffer in &compute.buffer_reads {
                        let imported = self
                            .buffers
                            .get(buffer.0 as usize)
                            .is_some_and(|resource| resource.external);
                        if !imported && !buffer_writers.contains_key(buffer) {
                            return Err(GraphError::ReadBeforeWriteBuffer { buffer: *buffer });
                        }
                    }
                }
                Pass::BufferCompute(compute) => {
                    for buffer in &compute.reads {
                        let imported = self
                            .buffers
                            .get(buffer.0 as usize)
                            .is_some_and(|resource| resource.external);
                        if !imported && !buffer_writers.contains_key(buffer) {
                            return Err(GraphError::ReadBeforeWriteBuffer { buffer: *buffer });
                        }
                    }
                }
                Pass::Upload { .. } | Pass::BufferUpload { .. } => {}
            }
        }

        let mut indegree = vec![0_usize; self.passes.len()];
        for outgoing in &edges {
            for &target in outgoing {
                indegree[target] += 1;
            }
        }
        let mut ready = (0..self.passes.len())
            .filter(|index| indegree[*index] == 0)
            .collect::<BTreeSet<_>>();
        let mut order = Vec::with_capacity(self.passes.len());
        while let Some(index) = ready.pop_first() {
            order.push(index);
            for &target in &edges[index] {
                indegree[target] -= 1;
                if indegree[target] == 0 {
                    ready.insert(target);
                }
            }
        }
        if order.len() != self.passes.len() {
            return Err(GraphError::DependencyCycle);
        }
        let passes = order
            .into_iter()
            .map(|index| self.passes[index].clone())
            .collect();

        Ok(RenderPlan {
            textures: self.textures,
            buffers: self.buffers,
            passes,
            shader_sources: self.shader_sources,
            history_textures: self.history_textures,
        })
    }

    fn has_texture(&self, id: TextureId) -> bool {
        self.textures
            .get(id.0 as usize)
            .is_some_and(|resource| resource.id == id)
    }

    fn has_buffer(&self, id: BufferId) -> bool {
        self.buffers
            .get(id.0 as usize)
            .is_some_and(|resource| resource.id == id)
    }

    fn texture_resource(&self, id: TextureId) -> Option<&TextureResource> {
        self.textures
            .get(id.0 as usize)
            .filter(|resource| resource.id == id)
    }

    fn buffer_resource(&self, id: BufferId) -> Option<&BufferResource> {
        self.buffers
            .get(id.0 as usize)
            .filter(|resource| resource.id == id)
    }
}

fn pass_reads(pass: &Pass, texture: TextureId) -> bool {
    match pass {
        Pass::Upload { .. } | Pass::BufferUpload { .. } | Pass::BufferCompute(_) => false,
        Pass::Compute(compute) => compute.reads.contains(&texture),
        Pass::MixedCompute(compute) => compute.reads.contains(&texture),
    }
}

fn pass_reads_buffer(pass: &Pass, buffer: BufferId) -> bool {
    match pass {
        Pass::BufferCompute(compute) => compute.reads.contains(&buffer),
        Pass::MixedCompute(compute) => compute.buffer_reads.contains(&buffer),
        Pass::Upload { .. } | Pass::BufferUpload { .. } | Pass::Compute(_) => false,
    }
}

/// Errors returned while building or validating a render graph.
#[derive(Debug, PartialEq, Eq)]
pub enum GraphError {
    /// A resource descriptor is invalid.
    InvalidDescriptor(DescriptorError),
    /// A pass references a resource that is not declared in this graph.
    UnknownTexture { texture: TextureId },
    /// A pass references a buffer that is not declared in this graph.
    UnknownBuffer { buffer: BufferId },
    /// A compute pass has a zero workgroup dimension.
    ZeroDispatch { label: String },
    /// A mixed pass supports at most one input and one output texture.
    MixedTextureArity { label: String },
    /// Mixed storage bindings must start at slot 2 and remain contiguous.
    NonSequentialBindingSlot { label: String },
    /// A pass declares a resource as both read and write.
    ReadWriteAlias { label: String },
    /// A pass reads a resource before any pass writes it.
    ReadBeforeWrite { texture: TextureId },
    /// A pass reads a buffer before any pass writes it.
    ReadBeforeWriteBuffer { buffer: BufferId },
    /// A buffer pass declares the same buffer as read and write.
    ReadWriteBufferAlias { label: String },
    /// A storage buffer does not declare the required usage.
    MissingBufferUsage {
        buffer: BufferId,
        required: BufferUsage,
    },
    /// A buffer binding range is outside its declaration.
    InvalidBufferRange(BufferRangeError),
    /// Two buffer bindings use the same shader slot.
    DuplicateBindingSlot { label: String, slot: u32 },
    /// A binding access mode is not represented in the pass read/write sets.
    BindingAccessMismatch {
        label: String,
        buffer: BufferId,
        access: Access,
    },
    /// A buffer upload exceeds the host address space.
    BufferUploadTooLarge { buffer: BufferId },
    /// A buffer upload has a different length than its declaration.
    BufferUploadLength {
        buffer: BufferId,
        expected: usize,
        actual: usize,
    },
    /// A persistent history resource is read-only inside a graph.
    HistoryWrite { texture: TextureId },
    /// A graph operation requires a texture format that the resource does not provide.
    UnsupportedTextureFormat { texture: TextureId },
    /// An upload size cannot be represented by the host allocation type.
    UploadTooLarge { texture: TextureId },
    /// An upload does not match the declared resource size.
    UploadLength {
        /// Destination texture.
        texture: TextureId,
        /// Required byte count.
        expected: usize,
        /// Supplied byte count.
        actual: usize,
    },
    /// A pass requires a texture usage flag that the resource did not declare.
    MissingTextureUsage {
        /// Texture that lacks the required usage.
        texture: TextureId,
        /// Usage required by the graph operation.
        required: TextureUsage,
    },
    /// A logical shader ID was registered with two different sources.
    ShaderSourceConflict { shader: ShaderId },
    /// A validated plan does not contain an upload for the requested texture.
    MissingUpload { texture: TextureId },
    /// A transient output has no upload or compute pass producing its contents.
    OutputNotProduced { texture: TextureId },
    /// Pass dependencies form a cycle and cannot be scheduled.
    DependencyCycle,
}

impl fmt::Display for GraphError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDescriptor(error) => {
                write!(formatter, "invalid graph descriptor: {error}")
            }
            Self::UnknownTexture { texture } => write!(formatter, "unknown texture {texture:?}"),
            Self::UnknownBuffer { buffer } => write!(formatter, "unknown buffer {buffer:?}"),
            Self::ZeroDispatch { label } => {
                write!(formatter, "pass {label:?} has a zero dispatch dimension")
            }
            Self::MixedTextureArity { label } => write!(
                formatter,
                "mixed pass {label:?} must have at most one input and one output texture"
            ),
            Self::NonSequentialBindingSlot { label } => write!(
                formatter,
                "mixed pass {label:?} storage bindings must be contiguous after texture bindings"
            ),
            Self::ReadWriteAlias { label } => write!(
                formatter,
                "pass {label:?} reads and writes the same texture"
            ),
            Self::ReadWriteBufferAlias { label } => write!(
                formatter,
                "buffer pass {label:?} reads and writes the same buffer"
            ),
            Self::ReadBeforeWrite { texture } => write!(
                formatter,
                "texture {texture:?} is read before it is written"
            ),
            Self::ReadBeforeWriteBuffer { buffer } => {
                write!(formatter, "buffer {buffer:?} is read before it is written")
            }
            Self::DuplicateBindingSlot { label, slot } => write!(
                formatter,
                "buffer pass {label:?} declares binding slot {slot} more than once"
            ),
            Self::BindingAccessMismatch {
                label,
                buffer,
                access,
            } => write!(
                formatter,
                "buffer pass {label:?} declares {access:?} access for {buffer:?} inconsistently"
            ),
            Self::MissingBufferUsage { buffer, required } => write!(
                formatter,
                "buffer {buffer:?} does not declare required usage {required:?}"
            ),
            Self::InvalidBufferRange(error) => write!(formatter, "invalid buffer range: {error}"),
            Self::BufferUploadTooLarge { buffer } => {
                write!(
                    formatter,
                    "upload for buffer {buffer:?} exceeds host limits"
                )
            }
            Self::BufferUploadLength {
                buffer,
                expected,
                actual,
            } => write!(
                formatter,
                "upload for buffer {buffer:?} has {actual} bytes, expected {expected}"
            ),
            Self::HistoryWrite { texture } => {
                write!(
                    formatter,
                    "history texture {texture:?} cannot be written by a graph pass"
                )
            }
            Self::UnsupportedTextureFormat { texture } => write!(
                formatter,
                "texture {texture:?} has an unsupported format for this operation"
            ),
            Self::UploadTooLarge { texture } => {
                write!(
                    formatter,
                    "upload for texture {texture:?} exceeds host limits"
                )
            }
            Self::UploadLength {
                texture,
                expected,
                actual,
            } => write!(
                formatter,
                "upload for texture {texture:?} has {actual} bytes, expected {expected}"
            ),
            Self::MissingTextureUsage { texture, required } => write!(
                formatter,
                "texture {texture:?} does not declare required usage {required:?}"
            ),
            Self::ShaderSourceConflict { shader } => {
                write!(
                    formatter,
                    "shader {shader:?} was registered with conflicting sources"
                )
            }
            Self::MissingUpload { texture } => {
                write!(formatter, "plan has no upload for texture {texture:?}")
            }
            Self::OutputNotProduced { texture } => {
                write!(formatter, "transient output {texture:?} is never produced")
            }
            Self::DependencyCycle => {
                formatter.write_str("render graph contains a dependency cycle")
            }
        }
    }
}

impl Error for GraphError {}

/// A backend that can execute a validated neutral plan.
pub trait Backend {
    /// Backend-specific error type.
    type Error: Error + Send + Sync + 'static;
    /// Backend-specific command encoder.
    type Encoder;
    /// Backend-specific completion token.
    type Submission;

    /// Returns the backend capabilities that are stable for its lifetime.
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            dimensions: &[],
            formats: &[],
            max_additional_sampled_resources: 0,
            supports_native_shaders: false,
        }
    }

    /// Begins encoding work for one semantic frame.
    fn begin_frame(&mut self, frame: &FrameDesc) -> Result<Self::Encoder, Self::Error>;

    /// Encodes a complete plan into the supplied encoder.
    fn execute_plan(
        &mut self,
        plan: &RenderPlan,
        encoder: &mut Self::Encoder,
    ) -> Result<(), Self::Error>;

    /// Submits all commands recorded in the encoder.
    fn submit(&mut self, encoder: Self::Encoder) -> Result<Self::Submission, Self::Error>;

    /// Discards an encoder after plan encoding failed and releases its frame resources.
    fn abort(&mut self, _encoder: Self::Encoder) {}

    /// Polls whether a submitted frame has completed without blocking.
    fn poll_submission(
        &mut self,
        submission: &mut Self::Submission,
    ) -> Result<SubmissionStatus, Self::Error>;
}

/// Completion state returned by a non-blocking backend poll.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmissionStatus {
    /// The submitted work is still in flight.
    Pending,
    /// The submitted work has completed and its resources may be retired.
    Ready,
}

/// Executes complete plans with one concrete, statically selected backend.
pub struct Executor<B> {
    backend: B,
}

impl<B> Executor<B> {
    /// Creates an executor around a backend instance.
    pub const fn new(backend: B) -> Self {
        Self { backend }
    }

    /// Borrows the backend for configuration or diagnostics.
    pub const fn backend(&self) -> &B {
        &self.backend
    }

    /// Mutably borrows the backend for configuration or diagnostics.
    pub const fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }
}

impl<B: Backend> Executor<B> {
    /// Encodes and submits a complete plan as one backend submission.
    pub fn execute(
        &mut self,
        frame: &FrameDesc,
        plan: &RenderPlan,
    ) -> Result<B::Submission, B::Error> {
        let mut encoder = self.backend.begin_frame(frame)?;
        if let Err(error) = self.backend.execute_plan(plan, &mut encoder) {
            self.backend.abort(encoder);
            return Err(error);
        }
        self.backend.submit(encoder)
    }

    /// Fuses supported typed pointwise pairs and executes the resulting plan.
    ///
    /// The plan is cloned so callers can retain a canonical unfused plan for diagnostics or
    /// caching. Backends that maintain their own plan cache can pre-fuse once and call
    /// [`Self::execute`] for the hot loop.
    pub fn execute_optimized(
        &mut self,
        frame: &FrameDesc,
        plan: &RenderPlan,
    ) -> Result<(B::Submission, FusionReport), B::Error> {
        let mut optimized = plan.clone();
        let report = optimized.fuse_pointwise();
        self.execute(frame, &optimized)
            .map(|submission| (submission, report))
    }

    /// Polls a submission without blocking the caller.
    pub fn poll_submission(
        &mut self,
        submission: &mut B::Submission,
    ) -> Result<SubmissionStatus, B::Error> {
        self.backend.poll_submission(submission)
    }
}

#[cfg(test)]
#[path = "gpu_tests.rs"]
mod tests;
