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
    AlphaMode, ColorMetadata, ColorSpace, DescriptorError, Extent, FrameDesc, ImageDesc,
    PixelFormat, ResourceDimension, Roi, TextureDesc, TextureUsage, TileGrid, TileGridError,
    TileWindow, Timestamp,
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
    /// A compute dispatch.
    Compute(ComputePass),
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

/// An immutable validated execution plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderPlan {
    textures: Vec<TextureResource>,
    passes: Vec<Pass>,
    shader_sources: Vec<(ShaderId, String)>,
    history_textures: Vec<TextureId>,
}

impl RenderPlan {
    /// Returns all logical textures in declaration order.
    pub fn textures(&self) -> &[TextureResource] {
        &self.textures
    }

    /// Returns all passes in execution order.
    pub fn passes(&self) -> &[Pass] {
        &self.passes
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
    passes: Vec<Pass>,
    shader_sources: Vec<(ShaderId, String)>,
    history_textures: Vec<TextureId>,
}

impl RenderGraph {
    /// Creates an empty graph.
    pub const fn new() -> Self {
        Self {
            textures: Vec::new(),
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

    /// Validates and freezes the graph into an immutable render plan.
    pub fn finish(self) -> Result<RenderPlan, GraphError> {
        let mut writers = HashMap::<TextureId, Vec<usize>>::new();
        for (index, pass) in self.passes.iter().enumerate() {
            let texture = match pass {
                Pass::Upload { texture, .. } => *texture,
                Pass::Compute(compute) => {
                    for texture in &compute.writes {
                        writers.entry(*texture).or_default().push(index);
                    }
                    continue;
                }
            };
            writers.entry(texture).or_default().push(index);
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
        for pass in &self.passes {
            if let Pass::Compute(compute) = pass {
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

    fn texture_resource(&self, id: TextureId) -> Option<&TextureResource> {
        self.textures
            .get(id.0 as usize)
            .filter(|resource| resource.id == id)
    }
}

fn pass_reads(pass: &Pass, texture: TextureId) -> bool {
    match pass {
        Pass::Upload { .. } => false,
        Pass::Compute(compute) => compute.reads.contains(&texture),
    }
}

/// Errors returned while building or validating a render graph.
#[derive(Debug, PartialEq, Eq)]
pub enum GraphError {
    /// A resource descriptor is invalid.
    InvalidDescriptor(DescriptorError),
    /// A pass references a resource that is not declared in this graph.
    UnknownTexture { texture: TextureId },
    /// A compute pass has a zero workgroup dimension.
    ZeroDispatch { label: String },
    /// A pass declares a resource as both read and write.
    ReadWriteAlias { label: String },
    /// A pass reads a resource before any pass writes it.
    ReadBeforeWrite { texture: TextureId },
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
            Self::ZeroDispatch { label } => {
                write!(formatter, "pass {label:?} has a zero dispatch dimension")
            }
            Self::ReadWriteAlias { label } => write!(
                formatter,
                "pass {label:?} reads and writes the same texture"
            ),
            Self::ReadBeforeWrite { texture } => write!(
                formatter,
                "texture {texture:?} is read before it is written"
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
mod tests {
    use super::*;

    fn texture(usage: TextureUsage) -> TextureDesc {
        TextureDesc::rgba8_2d(8, 8, usage)
    }

    #[test]
    fn freezes_a_valid_compute_plan() {
        let mut graph = RenderGraph::new();
        let output = graph
            .create_texture(texture(TextureUsage::STORAGE))
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "fill".into(),
                shader: ShaderId::new("fill"),
                reads: vec![],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![],
            })
            .unwrap();

        let plan = graph.finish().unwrap();
        assert_eq!(plan.textures().len(), 1);
        assert_eq!(plan.passes().len(), 1);
    }

    #[test]
    fn optimizer_removes_passes_unrelated_to_selected_output() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(texture(TextureUsage::SAMPLED))
            .unwrap();
        let intermediate = graph
            .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
            .unwrap();
        let output = graph
            .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
            .unwrap();
        let dead = graph
            .create_texture(texture(TextureUsage::STORAGE))
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "first".into(),
                shader: ShaderId::new("first"),
                reads: vec![input],
                writes: vec![intermediate],
                workgroups: [1, 1, 1],
                parameters: vec![1],
            })
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "dead".into(),
                shader: ShaderId::new("dead"),
                reads: vec![],
                writes: vec![dead],
                workgroups: [1, 1, 1],
                parameters: vec![2],
            })
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "second".into(),
                shader: ShaderId::new("second"),
                reads: vec![intermediate],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![3],
            })
            .unwrap();

        let plan = graph.finish().unwrap();
        let (optimized, report) = plan.optimize_for(output).unwrap();
        assert_eq!(
            report,
            OptimizationReport {
                original_passes: 3,
                retained_passes: 2,
            }
        );
        assert_eq!(optimized.passes().len(), 2);
        match &optimized.passes()[0] {
            Pass::Compute(pass) => assert_eq!(pass.label, "first"),
            Pass::Upload { .. } => panic!("expected compute pass"),
        }
        match &optimized.passes()[1] {
            Pass::Compute(pass) => assert_eq!(pass.label, "second"),
            Pass::Upload { .. } => panic!("expected compute pass"),
        }
    }

    #[test]
    fn plan_cache_key_changes_with_parameters_and_capabilities() {
        let mut graph = RenderGraph::new();
        let output = graph
            .create_texture(texture(TextureUsage::STORAGE))
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "fill".into(),
                shader: ShaderId::new("fill"),
                reads: vec![],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![1],
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        let capabilities = TraceBackend::new().capabilities();
        let changed_capabilities = BackendCapabilities {
            max_additional_sampled_resources: capabilities.max_additional_sampled_resources - 1,
            ..capabilities
        };
        assert_ne!(
            plan.cache_key(capabilities),
            plan.cache_key(changed_capabilities)
        );
    }

    #[test]
    fn optimizer_reports_only_known_pointwise_fusion_candidates() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(texture(TextureUsage::SAMPLED | TextureUsage::COPY_DST))
            .unwrap();
        let middle = graph
            .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
            .unwrap();
        let output = graph
            .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "levels".into(),
                shader: ShaderId::new("motionforge.levels"),
                reads: vec![input],
                writes: vec![middle],
                workgroups: [1, 1, 1],
                parameters: vec![0; 16],
            })
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "exposure".into(),
                shader: ShaderId::new("motionforge.exposure"),
                reads: vec![middle],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![0; 16],
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        assert_eq!(
            plan.pointwise_fusion_candidates(),
            vec![FusionCandidate {
                first: PassId(0),
                second: PassId(1)
            }]
        );
    }

    #[test]
    fn optimizer_replaces_exposure_gamma_with_executable_shader() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(texture(TextureUsage::SAMPLED))
            .unwrap();
        let middle = graph
            .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
            .unwrap();
        let output = graph
            .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "exposure".into(),
                shader: ShaderId::new("motionforge.exposure"),
                reads: vec![input],
                writes: vec![middle],
                workgroups: [1, 1, 1],
                parameters: vec![1; 16],
            })
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "gamma".into(),
                shader: ShaderId::new("motionforge.gamma"),
                reads: vec![middle],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![2; 16],
            })
            .unwrap();
        let mut plan = graph.finish().unwrap();
        let report = plan.fuse_pointwise();
        assert_eq!(report.fused_passes, 1);
        assert_eq!(plan.passes().len(), 1);
        let Pass::Compute(pass) = &plan.passes()[0] else {
            panic!("fusion must retain a compute pass")
        };
        assert_eq!(pass.shader.as_str(), "motionforge.fused.exposure-gamma");
        assert_eq!(pass.parameters, [vec![1; 16], vec![2; 16]].concat());
        assert!(plan.shader_source(&pass.shader).is_some_and(|source| {
            source.contains("params.exposure") && source.contains("params.gamma")
        }));
    }

    #[test]
    fn tile_lowering_preserves_halo_and_roi_selection() {
        let mut graph = RenderGraph::new();
        let output = graph
            .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
            .unwrap();
        let plan = graph.finish().unwrap();
        let grid = TileGrid::new(
            Extent::new_2d(8, 8),
            motionforge_core::TileShape::new(4, 4, 1).unwrap(),
        )
        .unwrap();
        let lowered = plan
            .lower_tiles(output, grid, Roi::new(4, 4, 1, 1).unwrap())
            .unwrap();
        assert_eq!(lowered.windows().len(), 1);
        assert_eq!(lowered.windows()[0].core.x, 4);
        assert_eq!(lowered.windows()[0].source.x, 3);
    }

    #[test]
    fn plan_cache_key_ignores_upload_payload_but_keeps_upload_shape() {
        let mut first = RenderGraph::new();
        let output = first
            .import_texture(texture(TextureUsage::SAMPLED | TextureUsage::COPY_DST))
            .unwrap();
        first.add_upload(output, vec![1; 256]).unwrap();
        let first = first.finish().unwrap();

        let mut second = RenderGraph::new();
        let output = second
            .import_texture(texture(TextureUsage::SAMPLED | TextureUsage::COPY_DST))
            .unwrap();
        second.add_upload(output, vec![9; 256]).unwrap();
        let second = second.finish().unwrap();

        let capabilities = TraceBackend::new().capabilities();
        assert_eq!(
            first.cache_key(capabilities),
            second.cache_key(capabilities)
        );

        let mut different_length = RenderGraph::new();
        let mut smaller_texture = texture(TextureUsage::SAMPLED | TextureUsage::COPY_DST);
        smaller_texture.extent = Extent::new_2d(4, 8);
        let output = different_length.import_texture(smaller_texture).unwrap();
        different_length.add_upload(output, vec![1; 128]).unwrap();
        let different_length = different_length.finish().unwrap();
        assert_ne!(
            first.cache_key(capabilities),
            different_length.cache_key(capabilities)
        );
    }

    #[test]
    fn optimizer_rejects_unproduced_transient_output() {
        let mut graph = RenderGraph::new();
        let output = graph
            .create_texture(texture(TextureUsage::STORAGE))
            .unwrap();
        let plan = graph.finish().unwrap();
        assert_eq!(
            plan.optimize_for(output),
            Err(GraphError::OutputNotProduced { texture: output })
        );
    }

    #[test]
    fn propagates_semantic_image_metadata_through_render_plans() {
        let mut graph = RenderGraph::new();
        let image = ImageDesc::rgba8_color(8, 8).unwrap();
        let texture = graph.import_image(image.clone()).unwrap();

        assert_eq!(graph.image_desc(texture), Some(&image));
        let plan = graph.finish().unwrap();
        assert_eq!(plan.textures()[0].image, Some(image));
        assert!(plan.textures()[0].external);
    }

    #[test]
    fn history_resources_are_read_only_graph_inputs() {
        let mut graph = RenderGraph::new();
        let history = graph
            .import_history_texture(texture(TextureUsage::SAMPLED))
            .unwrap();
        let output = graph
            .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "history copy".into(),
                shader: ShaderId::new("history.copy"),
                reads: vec![history],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![1],
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        assert_eq!(plan.history_textures(), &[history]);
        assert!(plan.is_history_texture(history));
    }

    #[test]
    fn history_resources_reject_graph_writes() {
        let mut graph = RenderGraph::new();
        let history = graph
            .import_history_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
            .unwrap();
        assert_eq!(
            graph.add_compute_pass(ComputePass {
                label: "invalid history write".into(),
                shader: ShaderId::new("history.write"),
                reads: vec![],
                writes: vec![history],
                workgroups: [1, 1, 1],
                parameters: vec![1],
            }),
            Err(GraphError::HistoryWrite { texture: history })
        );
    }

    #[test]
    fn trace_capabilities_cover_the_neutral_resource_model() {
        let capabilities = crate::TraceBackend::new().capabilities();
        assert!(capabilities.supports_dimension(ResourceDimension::D2));
        assert!(capabilities.supports_dimension(ResourceDimension::D3));
        assert!(capabilities.supports_format(PixelFormat::Rgba32Float));
        assert_eq!(capabilities.max_additional_sampled_resources, usize::MAX);
        assert!(capabilities.supports_native_shaders);
    }

    #[test]
    fn rejects_read_before_write() {
        let mut graph = RenderGraph::new();
        let texture = graph
            .create_texture(texture(TextureUsage::SAMPLED))
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "read".into(),
                shader: ShaderId::new("read"),
                reads: vec![texture],
                writes: vec![],
                workgroups: [1, 1, 1],
                parameters: vec![],
            })
            .unwrap();

        assert_eq!(graph.finish(), Err(GraphError::ReadBeforeWrite { texture }));
    }

    #[test]
    fn schedules_a_reader_after_a_writer_added_later() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(texture(TextureUsage::SAMPLED))
            .unwrap();
        let intermediate = graph
            .create_texture(texture(TextureUsage::STORAGE | TextureUsage::SAMPLED))
            .unwrap();
        let output = graph
            .create_texture(texture(TextureUsage::STORAGE))
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "reader declared first".into(),
                shader: ShaderId::new("reader"),
                reads: vec![intermediate],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![0],
            })
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "writer declared second".into(),
                shader: ShaderId::new("writer"),
                reads: vec![input],
                writes: vec![intermediate],
                workgroups: [1, 1, 1],
                parameters: vec![0],
            })
            .unwrap();

        let plan = graph.finish().unwrap();
        let labels = plan
            .passes()
            .iter()
            .map(|pass| match pass {
                Pass::Compute(compute) => compute.label.as_str(),
                Pass::Upload { .. } => "upload",
            })
            .collect::<Vec<_>>();
        assert_eq!(labels, ["writer declared second", "reader declared first"]);
    }

    #[test]
    fn rejects_dependency_cycles() {
        let mut graph = RenderGraph::new();
        let first = graph
            .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
            .unwrap();
        let second = graph
            .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "first".into(),
                shader: ShaderId::new("first"),
                reads: vec![second],
                writes: vec![first],
                workgroups: [1, 1, 1],
                parameters: vec![0],
            })
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "second".into(),
                shader: ShaderId::new("second"),
                reads: vec![first],
                writes: vec![second],
                workgroups: [1, 1, 1],
                parameters: vec![0],
            })
            .unwrap();

        assert_eq!(graph.finish(), Err(GraphError::DependencyCycle));
    }

    #[test]
    fn permits_reads_from_imported_resources() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(texture(TextureUsage::SAMPLED))
            .unwrap();
        let output = graph
            .create_texture(texture(TextureUsage::STORAGE))
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "copy".into(),
                shader: ShaderId::new("copy"),
                reads: vec![input],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![],
            })
            .unwrap();

        assert!(graph.finish().is_ok());
    }

    #[test]
    fn rejects_compute_usage_contract_mismatches() {
        let mut graph = RenderGraph::new();
        let input = graph
            .create_texture(texture(TextureUsage::COPY_DST))
            .unwrap();
        let output = graph
            .create_texture(texture(TextureUsage::SAMPLED))
            .unwrap();

        assert_eq!(
            graph.add_compute_pass(ComputePass {
                label: "invalid read".into(),
                shader: ShaderId::new("invalid"),
                reads: vec![input],
                writes: vec![],
                workgroups: [1, 1, 1],
                parameters: vec![],
            }),
            Err(GraphError::MissingTextureUsage {
                texture: input,
                required: TextureUsage::SAMPLED,
            })
        );

        assert_eq!(
            graph.add_compute_pass(ComputePass {
                label: "invalid write".into(),
                shader: ShaderId::new("invalid"),
                reads: vec![],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![],
            }),
            Err(GraphError::MissingTextureUsage {
                texture: output,
                required: TextureUsage::STORAGE,
            })
        );
    }

    #[test]
    fn rejects_upload_without_copy_destination_usage() {
        let mut graph = RenderGraph::new();
        let texture = graph
            .create_texture(texture(TextureUsage::SAMPLED))
            .unwrap();
        assert_eq!(
            graph.add_upload(texture, vec![0; 8 * 8 * 4]),
            Err(GraphError::MissingTextureUsage {
                texture,
                required: TextureUsage::COPY_DST,
            })
        );
    }

    struct RecordingBackend {
        begin_count: usize,
        encode_count: usize,
        submit_count: usize,
    }

    impl Backend for RecordingBackend {
        type Error = std::convert::Infallible;
        type Encoder = usize;
        type Submission = usize;

        fn begin_frame(&mut self, _frame: &FrameDesc) -> Result<Self::Encoder, Self::Error> {
            self.begin_count += 1;
            Ok(0)
        }

        fn execute_plan(
            &mut self,
            plan: &RenderPlan,
            encoder: &mut Self::Encoder,
        ) -> Result<(), Self::Error> {
            self.encode_count += plan.passes().len();
            *encoder += plan.passes().len();
            Ok(())
        }

        fn submit(&mut self, encoder: Self::Encoder) -> Result<Self::Submission, Self::Error> {
            self.submit_count += 1;
            Ok(encoder)
        }

        fn poll_submission(
            &mut self,
            _submission: &mut Self::Submission,
        ) -> Result<SubmissionStatus, Self::Error> {
            Ok(SubmissionStatus::Ready)
        }
    }

    #[test]
    fn executor_submits_a_complete_plan_once() {
        let mut graph = RenderGraph::new();
        let output = graph
            .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "first".into(),
                shader: ShaderId::new("first"),
                reads: vec![],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![],
            })
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "second".into(),
                shader: ShaderId::new("second"),
                reads: vec![output],
                writes: vec![],
                workgroups: [1, 1, 1],
                parameters: vec![],
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: texture(TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        let mut executor = Executor::new(RecordingBackend {
            begin_count: 0,
            encode_count: 0,
            submit_count: 0,
        });

        assert_eq!(executor.execute(&frame, &plan), Ok(2));
        assert_eq!(executor.backend().begin_count, 1);
        assert_eq!(executor.backend().encode_count, 2);
        assert_eq!(executor.backend().submit_count, 1);
    }

    #[test]
    fn trace_backend_preserves_plan_order_and_submission_boundaries() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                4,
                4,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let output = graph
            .create_texture(TextureDesc::rgba8_2d(
                4,
                4,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ))
            .unwrap();
        graph.add_upload(input, vec![0; 4 * 4 * 4]).unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "trace-copy".into(),
                shader: ShaderId::new("trace.copy"),
                reads: vec![input],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![0; 16],
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: TextureDesc::rgba8_2d(4, 4, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        let mut executor = Executor::new(TraceBackend::new());
        let mut submission = executor.execute(&frame, &plan).unwrap();
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            SubmissionStatus::Ready
        );
        assert_eq!(
            executor.backend().events(),
            &[
                trace::TraceEvent::BeginFrame { index: 0 },
                trace::TraceEvent::EncodePass {
                    kind: "upload",
                    label: "texture-0".into(),
                },
                trace::TraceEvent::EncodePass {
                    kind: "compute",
                    label: "trace-copy".into(),
                },
                trace::TraceEvent::Submit { index: 0 },
            ]
        );
    }
}
