//! GPU rendering backend for MotionForge, built on wgpu.

mod backend;
mod blur;

pub use backend::{ReadbackTicket, WgpuBackend, WgpuBackendError, WgpuSubmission};
pub use blur::{GaussianBlurRunner, GpuBlurError};

use std::{collections::HashMap, error::Error, fmt};

/// Identifies a shader source registered in a [`GraphicsContext`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ShaderId(String);

impl ShaderId {
    /// Creates an identifier that remains stable across pipeline cache lookups.
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// Returns the identifier text used in logs and asset registries.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Identifies an entry point declared by a shader module.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EntryPointId(String);

impl EntryPointId {
    /// Creates an entry-point identifier, such as `vs_main` or `blur_horizontal`.
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// Returns the entry-point name expected by wgpu pipeline descriptors.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Identifies a bind-group layout arrangement used by a pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PipelineLayoutId(pub u64);

/// Stable shader overrides that participate in compute-pipeline identity.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ShaderConstants(Vec<ShaderConstant>);

impl ShaderConstants {
    /// Inserts or replaces an override constant while preserving deterministic key ordering.
    pub fn set(&mut self, name: impl Into<String>, value: f64) {
        let constant = ShaderConstant {
            name: name.into(),
            value_bits: value.to_bits(),
        };

        match self
            .0
            .binary_search_by(|existing| existing.name.cmp(&constant.name))
        {
            Ok(index) => self.0[index] = constant,
            Err(index) => self.0.insert(index, constant),
        }
    }

    /// Iterates over the constants as shader names and exact floating-point values.
    pub fn iter(&self) -> impl Iterator<Item = (&str, f64)> {
        self.0
            .iter()
            .map(|constant| (constant.name.as_str(), f64::from_bits(constant.value_bits)))
    }
}

/// One shader override represented by its IEEE 754 bit pattern.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ShaderConstant {
    name: String,
    value_bits: u64,
}

/// Identifies a concrete render-pipeline variant.
///
/// Every field that changes the supplied `wgpu::RenderPipelineDescriptor` must also be reflected
/// in this key, including blend, depth, primitive, target format, and sample count.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RenderPipelineKey {
    /// Shader module containing the vertex and fragment entry points.
    pub shader: ShaderId,
    /// Bind-group layout arrangement used by this pipeline.
    pub layout: PipelineLayoutId,
    /// Vertex shader entry point.
    pub vertex_entry: EntryPointId,
    /// Fragment shader entry point, or `None` for a depth-only pipeline.
    pub fragment_entry: Option<EntryPointId>,
    /// Color target format, or `None` for a depth-only pipeline.
    pub target_format: Option<wgpu::TextureFormat>,
    /// Color blend configuration.
    pub blend: Option<wgpu::BlendState>,
    /// Primitive assembly and rasterization configuration.
    pub primitive: wgpu::PrimitiveState,
    /// Depth and stencil configuration.
    pub depth_stencil: Option<wgpu::DepthStencilState>,
    /// Number of samples per pixel.
    pub sample_count: u32,
    /// Caller-defined identity for vertex layouts, shader overrides, multiview, and other state
    /// not represented by the fields above.
    pub variant: u64,
}

/// Identifies a concrete compute-pipeline variant.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ComputePipelineKey {
    /// Shader module containing the compute entry point.
    pub shader: ShaderId,
    /// Bind-group layout arrangement used by this pipeline.
    pub layout: PipelineLayoutId,
    /// Compute shader entry point.
    pub entry: EntryPointId,
    /// Compile-time shader overrides used to build this variant.
    pub constants: ShaderConstants,
    /// Caller-defined identity for any descriptor state not represented above.
    pub variant: u64,
}

/// Identifies either a render or compute pipeline in the shared registry.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum PipelineKey {
    /// A rasterization pipeline.
    Render(RenderPipelineKey),
    /// A compute pipeline.
    Compute(ComputePipelineKey),
}

impl PipelineKey {
    fn shader(&self) -> &ShaderId {
        match self {
            Self::Render(key) => &key.shader,
            Self::Compute(key) => &key.shader,
        }
    }
}

/// A compiled pipeline returned by the shared registry.
pub enum Pipeline {
    /// A pipeline used by a render pass.
    Render(wgpu::RenderPipeline),
    /// A pipeline used by a compute pass.
    Compute(wgpu::ComputePipeline),
}

impl Pipeline {
    /// Returns the render pipeline when this is the render variant.
    pub fn as_render(&self) -> Option<&wgpu::RenderPipeline> {
        match self {
            Self::Render(pipeline) => Some(pipeline),
            Self::Compute(_) => None,
        }
    }

    /// Returns the compute pipeline when this is the compute variant.
    pub fn as_compute(&self) -> Option<&wgpu::ComputePipeline> {
        match self {
            Self::Render(_) => None,
            Self::Compute(pipeline) => Some(pipeline),
        }
    }
}

/// Borrows a wgpu descriptor together with its cache identity.
pub enum PipelineRequest<'a> {
    /// Requests a render pipeline.
    Render {
        /// Cache identity for the descriptor.
        key: RenderPipelineKey,
        /// wgpu descriptor used on a cache miss.
        descriptor: &'a wgpu::RenderPipelineDescriptor<'a>,
    },
    /// Requests a compute pipeline.
    Compute {
        /// Cache identity for the descriptor.
        key: ComputePipelineKey,
        /// wgpu descriptor used on a cache miss.
        descriptor: &'a wgpu::ComputePipelineDescriptor<'a>,
    },
}

impl PipelineRequest<'_> {
    fn key(&self) -> PipelineKey {
        match self {
            Self::Render { key, .. } => PipelineKey::Render(key.clone()),
            Self::Compute { key, .. } => PipelineKey::Compute(key.clone()),
        }
    }
}

/// Lazily creates and retains render and compute pipelines for one GPU context.
#[derive(Default)]
pub struct PipelineRegistry {
    pipelines: HashMap<PipelineKey, Pipeline>,
}

impl PipelineRegistry {
    /// Returns a cached pipeline or creates it from `request` on the first use.
    pub fn get_or_create<'a>(
        &mut self,
        device: &wgpu::Device,
        request: PipelineRequest<'a>,
    ) -> &Pipeline {
        let key = request.key();

        if !self.pipelines.contains_key(&key) {
            let pipeline = match request {
                PipelineRequest::Render { descriptor, .. } => {
                    Pipeline::Render(device.create_render_pipeline(descriptor))
                }
                PipelineRequest::Compute { descriptor, .. } => {
                    Pipeline::Compute(device.create_compute_pipeline(descriptor))
                }
            };
            self.pipelines.insert(key.clone(), pipeline);
        }

        self.pipelines
            .get(&key)
            .expect("pipeline was inserted before lookup")
    }

    /// Removes every pipeline compiled from `shader` and returns the number removed.
    pub fn invalidate_shader(&mut self, shader: &ShaderId) -> usize {
        let previous_len = self.pipelines.len();
        self.pipelines.retain(|key, _| key.shader() != shader);
        previous_len - self.pipelines.len()
    }

    /// Returns the number of compiled pipelines currently retained.
    pub fn len(&self) -> usize {
        self.pipelines.len()
    }

    /// Returns whether no pipelines have been compiled yet.
    pub fn is_empty(&self) -> bool {
        self.pipelines.is_empty()
    }
}

/// Stores shader modules compiled from registered WGSL sources.
#[derive(Default)]
pub struct ShaderLibrary {
    modules: HashMap<ShaderId, wgpu::ShaderModule>,
}

impl ShaderLibrary {
    /// Compiles `source` as WGSL and replaces a module with the same identifier.
    pub fn register_wgsl(
        &mut self,
        device: &wgpu::Device,
        id: ShaderId,
        source: &str,
    ) -> &wgpu::ShaderModule {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&id.0),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        self.modules.insert(id.clone(), module);
        self.modules
            .get(&id)
            .expect("shader module was inserted before lookup")
    }

    /// Returns a previously registered shader module.
    pub fn get(&self, id: &ShaderId) -> Option<&wgpu::ShaderModule> {
        self.modules.get(id)
    }
}

/// Errors that can occur while acquiring the application's GPU context.
#[derive(Debug)]
pub enum GraphicsContextError {
    /// No adapter satisfied the requested capabilities.
    Adapter(wgpu::RequestAdapterError),
    /// The selected adapter could not create the requested device.
    Device(wgpu::RequestDeviceError),
}

impl fmt::Display for GraphicsContextError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Adapter(error) => write!(formatter, "failed to acquire a GPU adapter: {error}"),
            Self::Device(error) => write!(formatter, "failed to create a GPU device: {error}"),
        }
    }
}

impl Error for GraphicsContextError {}

/// Owns the wgpu device, queue, shader modules, and compiled pipeline cache for one application.
pub struct GraphicsContext {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    shaders: ShaderLibrary,
    pipelines: PipelineRegistry,
}

impl GraphicsContext {
    /// Acquires the default adapter and device without requiring an async runtime.
    pub fn new() -> Result<Self, GraphicsContextError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .map_err(GraphicsContextError::Adapter)?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("MotionForge GPU"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::defaults(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(GraphicsContextError::Device)?;

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            shaders: ShaderLibrary::default(),
            pipelines: PipelineRegistry::default(),
        })
    }

    /// Returns the adapter selected for this context.
    pub fn adapter(&self) -> &wgpu::Adapter {
        &self.adapter
    }

    /// Returns the device used to allocate resources and create pipelines.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Returns the queue used to submit work and upload data.
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Registers WGSL and invalidates all cached pipelines compiled from the replaced shader.
    pub fn register_wgsl(&mut self, id: ShaderId, source: &str) -> &wgpu::ShaderModule {
        self.pipelines.invalidate_shader(&id);
        self.shaders.register_wgsl(&self.device, id, source)
    }

    /// Returns a registered shader module by its stable identifier.
    pub fn shader(&self, id: &ShaderId) -> Option<&wgpu::ShaderModule> {
        self.shaders.get(id)
    }

    /// Returns a cached pipeline or creates the requested variant on first use.
    pub fn pipeline(&mut self, request: PipelineRequest<'_>) -> &Pipeline {
        self.pipelines.get_or_create(&self.device, request)
    }

    /// Returns the number of currently cached pipelines.
    pub fn pipeline_count(&self) -> usize {
        self.pipelines.len()
    }

    /// Returns the instance used to create surfaces when presentation support is added.
    pub fn instance(&self) -> &wgpu::Instance {
        &self.instance
    }
}
