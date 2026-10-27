use crate::GraphicsContext;
use crate::WgpuBackendError;
use crate::storage::StorageRuntime;
use motionforge_algorithms::{GAUSSIAN_HORIZONTAL_WGSL, GAUSSIAN_VERTICAL_WGSL, SOBEL_WGSL};
use motionforge_core::{
    FrameDesc, PixelFormat, ResourceDimension, TemporalFrameAction, TemporalRequirements,
    TemporalScheduleError, TemporalScheduler, TextureDesc, TimelineError,
};
use motionforge_gpu::{
    Access, Backend, BufferId, MixedComputePass, Pass, RenderPlan, ShaderId, SubmissionStatus,
    TextureId, TextureResource,
};
use std::{
    collections::HashMap,
    error::Error,
    fmt,
    hash::{Hash, Hasher},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

fn aligned_uniform_size(size: usize) -> usize {
    size.max(16).next_multiple_of(16)
}

fn plan_texture(
    plan: &RenderPlan,
    texture: TextureId,
) -> Result<&TextureResource, WgpuBackendError> {
    plan.textures()
        .get(texture.index() as usize)
        .filter(|resource| resource.id == texture)
        .ok_or(WgpuBackendError::UnknownTexture { texture })
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct BindGroupLayoutKey {
    dimension: ResourceDimension,
    input_format: PixelFormat,
    output_format: PixelFormat,
    extra_dimensions: Vec<ResourceDimension>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ComputePipelineCacheKey {
    shader: ShaderId,
    dimension: ResourceDimension,
    input_format: PixelFormat,
    output_format: PixelFormat,
    extra_dimensions: Vec<ResourceDimension>,
    source_hash: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct MixedPipelineCacheKey {
    shader: ShaderId,
    input_format: Option<PixelFormat>,
    output_format: Option<PixelFormat>,
    buffer_access: Vec<Access>,
    has_parameters: bool,
    source_hash: u64,
}

type MixedLayoutCacheKey = (Option<PixelFormat>, Option<PixelFormat>, Vec<Access>, bool);

fn wgpu_texture_format(format: PixelFormat) -> wgpu::TextureFormat {
    match format {
        PixelFormat::Rgba8 => wgpu::TextureFormat::Rgba8Unorm,
        PixelFormat::Rgba16 => wgpu::TextureFormat::Rgba16Uint,
        PixelFormat::Rgba16Float => wgpu::TextureFormat::Rgba16Float,
        PixelFormat::Rgba32Float => wgpu::TextureFormat::Rgba32Float,
    }
}

fn wgpu_sample_type(format: PixelFormat) -> wgpu::TextureSampleType {
    match format {
        PixelFormat::Rgba16 => wgpu::TextureSampleType::Uint,
        PixelFormat::Rgba8 | PixelFormat::Rgba16Float | PixelFormat::Rgba32Float => {
            wgpu::TextureSampleType::Float { filterable: false }
        }
    }
}

/// Completion token for a submitted wgpu command buffer.
pub struct WgpuSubmission {
    pub(crate) receiver: std::sync::mpsc::Receiver<()>,
    pub(crate) slot_id: u64,
}

/// Commands recorded for one in-flight frame.
pub struct WgpuEncoder {
    pub(crate) slot_id: u64,
    pub(crate) command: Option<wgpu::CommandEncoder>,
}

/// A persistent GPU-resident ring of temporal textures.
///
/// History textures are owned independently from transient frame slots and therefore survive
/// frame submission recycling. The backend exposes copy operations instead of physical texture
/// handles so callers can keep the public MotionForge API backend-agnostic.
#[derive(Clone)]
pub struct GpuHistory {
    descriptor: TextureDesc,
    textures: Vec<wgpu::Texture>,
    next_slot: usize,
    latest_slot: Option<usize>,
    generation: u64,
}

impl GpuHistory {
    /// Returns the descriptor shared by every history slot.
    pub const fn descriptor(&self) -> TextureDesc {
        self.descriptor
    }

    /// Returns the bounded number of physical slots.
    pub fn capacity(&self) -> usize {
        self.textures.len()
    }

    /// Returns the stream generation, incremented on reset.
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns whether at least one frame has been written to the history.
    pub const fn is_initialized(&self) -> bool {
        self.latest_slot.is_some()
    }

    /// Returns the slot containing the newest written frame, if any.
    pub const fn latest_slot(&self) -> Option<usize> {
        self.latest_slot
    }

    /// Clears logical history state without reallocating GPU textures.
    pub fn reset(&mut self) {
        self.next_slot = 0;
        self.latest_slot = None;
        self.generation = self.generation.wrapping_add(1);
    }

    fn reserve_write_slot(&mut self) -> usize {
        let slot = self.next_slot;
        self.next_slot = (self.next_slot + 1) % self.textures.len();
        self.latest_slot = Some(slot);
        slot
    }
}

/// Coordinates timeline policy with a persistent GPU history ring.
pub struct GpuTemporalSession {
    scheduler: TemporalScheduler,
    history: GpuHistory,
}

impl GpuTemporalSession {
    /// Creates a temporal session with a bounded persistent history ring.
    pub fn new(
        backend: &WgpuBackend,
        descriptor: TextureDesc,
        capacity: usize,
        frame_duration: Option<f64>,
        timestamp_tolerance: f64,
        requirements: TemporalRequirements,
    ) -> Result<Self, TemporalSessionError> {
        let scheduler = TemporalScheduler::new(frame_duration, timestamp_tolerance, requirements)
            .map_err(TemporalSessionError::Timeline)?;
        let history = backend
            .create_history(descriptor, capacity)
            .map_err(TemporalSessionError::Backend)?;
        Ok(Self { scheduler, history })
    }

    /// Returns the persistent history ring managed by this session.
    pub const fn history(&self) -> &GpuHistory {
        &self.history
    }

    /// Returns the current history generation.
    pub const fn generation(&self) -> u64 {
        self.history.generation()
    }

    /// Applies timeline policy and binds history when it is valid for the current frame.
    ///
    /// `false` means the caller should bypass temporal effects for a first frame or after a
    /// reset, then call [`Self::commit_frame`] with that frame as the new history.
    pub fn prepare(
        &mut self,
        backend: &mut WgpuBackend,
        history_texture: TextureId,
        frame: FrameDesc,
    ) -> Result<(TemporalFrameAction, bool), TemporalSessionError> {
        let action = self
            .scheduler
            .observe(frame)
            .map_err(TemporalSessionError::Schedule)?;
        match action {
            TemporalFrameAction::Start | TemporalFrameAction::ResetHistory => {
                if matches!(action, TemporalFrameAction::ResetHistory) {
                    self.history.reset();
                }
                backend.unbind_history(history_texture);
                Ok((action, false))
            }
            TemporalFrameAction::Continue | TemporalFrameAction::HoldHistory => {
                if !self.history.is_initialized() {
                    return Err(TemporalSessionError::HistoryUnavailable);
                }
                backend.bind_history(history_texture, &self.history);
                Ok((action, true))
            }
        }
    }

    /// Copies a completed frame resource into the next persistent history slot.
    pub fn commit_frame(
        &mut self,
        backend: &mut WgpuBackend,
        encoder: &mut WgpuEncoder,
        source: TextureId,
    ) -> Result<usize, TemporalSessionError> {
        backend
            .copy_texture_to_history(encoder, source, &mut self.history)
            .map_err(TemporalSessionError::Backend)
    }
}

/// Errors returned by temporal GPU session orchestration.
#[derive(Debug)]
pub enum TemporalSessionError {
    /// The backend could not allocate or update persistent history.
    Backend(WgpuBackendError),
    /// The timeline configuration is invalid.
    Timeline(TimelineError),
    /// The effect policy rejected a discontinuity.
    Schedule(TemporalScheduleError),
    /// A continuous frame was requested before any frame had been committed.
    HistoryUnavailable,
}

impl fmt::Display for TemporalSessionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Backend(error) => write!(formatter, "temporal backend error: {error}"),
            Self::Timeline(error) => write!(formatter, "temporal timeline error: {error}"),
            Self::Schedule(error) => write!(formatter, "temporal schedule error: {error}"),
            Self::HistoryUnavailable => formatter.write_str("temporal history is not initialized"),
        }
    }
}

impl Error for TemporalSessionError {}

#[derive(Clone)]
pub(crate) struct FrameResources {
    textures: HashMap<TextureId, wgpu::Texture>,
    pub(crate) buffers: HashMap<BufferId, wgpu::Buffer>,
    buffer_descs: HashMap<BufferId, motionforge_core::BufferDesc>,
    views: HashMap<TextureId, wgpu::TextureView>,
    texture_descs: HashMap<TextureId, TextureDesc>,
    persistent_textures: std::collections::HashSet<TextureId>,
    parameter_buffers: Vec<(usize, wgpu::Buffer)>,
    readback_leases: Arc<AtomicUsize>,
    completed: bool,
}

/// An in-flight packed texture readback.
pub struct ReadbackTicket {
    buffer: Option<wgpu::Buffer>,
    map_sender: Option<std::sync::mpsc::Sender<Result<(), wgpu::BufferAsyncError>>>,
    receiver: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    width: u32,
    height: u32,
    depth: u32,
    padded_bytes_per_row: u32,
    bytes_per_texel: usize,
    buffer_size: u64,
    readback_leases: Arc<AtomicUsize>,
    lease_released: bool,
}

impl Drop for ReadbackTicket {
    fn drop(&mut self) {
        if !self.lease_released {
            self.readback_leases.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// The concrete backend that executes MotionForge render plans on wgpu.
pub struct WgpuBackend {
    pub(crate) context: GraphicsContext,
    bind_group_layouts: HashMap<BindGroupLayoutKey, wgpu::BindGroupLayout>,
    pipelines: HashMap<ComputePipelineCacheKey, wgpu::ComputePipeline>,
    mixed_layouts: HashMap<MixedLayoutCacheKey, wgpu::BindGroupLayout>,
    mixed_pipelines: HashMap<MixedPipelineCacheKey, wgpu::ComputePipeline>,
    shader_sources: HashMap<String, String>,
    pub(crate) frames: HashMap<u64, FrameResources>,
    free_frames: Vec<FrameResources>,
    next_slot_id: u64,
    active_slot_id: Option<u64>,
    max_in_flight: usize,
    texture_pool: HashMap<TextureDesc, Vec<wgpu::Texture>>,
    parameter_pool: HashMap<usize, Vec<wgpu::Buffer>>,
    readback_pool: HashMap<u64, Vec<wgpu::Buffer>>,
    history_bindings: HashMap<TextureId, GpuHistory>,
    pub(crate) storage_runtime: StorageRuntime,
}

impl WgpuBackend {
    /// Creates a headless backend with a reusable pipeline layout and empty resource set.
    pub fn new() -> Result<Self, WgpuBackendError> {
        let context =
            GraphicsContext::new().map_err(|error| WgpuBackendError::Context(error.to_string()))?;
        let create_bind_group_layout =
            |input_format,
             output_format,
             view_dimension,
             extra_dimensions: &[wgpu::TextureViewDimension]| {
                let mut entries = vec![
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu_sample_type(input_format),
                            view_dimension,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu_texture_format(output_format),
                            view_dimension,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ];
                for (index, extra_dimension) in extra_dimensions.iter().enumerate() {
                    entries.push(wgpu::BindGroupLayoutEntry {
                        binding: 3 + index as u32,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu_sample_type(input_format),
                            view_dimension: *extra_dimension,
                            multisampled: false,
                        },
                        count: None,
                    });
                }
                context
                    .device()
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("motionforge.plan.bindings"),
                        entries: &entries,
                    })
            };
        let mut bind_group_layouts = HashMap::new();
        for input_format in [
            PixelFormat::Rgba8,
            PixelFormat::Rgba16,
            PixelFormat::Rgba16Float,
            PixelFormat::Rgba32Float,
        ] {
            for output_format in [
                PixelFormat::Rgba8,
                PixelFormat::Rgba16,
                PixelFormat::Rgba16Float,
                PixelFormat::Rgba32Float,
            ] {
                for (dimension, view_dimension, extras) in [
                    (
                        ResourceDimension::D2,
                        wgpu::TextureViewDimension::D2,
                        vec![],
                    ),
                    (
                        ResourceDimension::D3,
                        wgpu::TextureViewDimension::D3,
                        vec![],
                    ),
                    (
                        ResourceDimension::D2,
                        wgpu::TextureViewDimension::D2,
                        vec![wgpu::TextureViewDimension::D2],
                    ),
                    (
                        ResourceDimension::D2,
                        wgpu::TextureViewDimension::D2,
                        vec![wgpu::TextureViewDimension::D3],
                    ),
                    (
                        ResourceDimension::D2,
                        wgpu::TextureViewDimension::D2,
                        vec![wgpu::TextureViewDimension::D2; 2],
                    ),
                    (
                        ResourceDimension::D2,
                        wgpu::TextureViewDimension::D2,
                        vec![wgpu::TextureViewDimension::D2; 3],
                    ),
                    (
                        ResourceDimension::D2,
                        wgpu::TextureViewDimension::D2,
                        vec![wgpu::TextureViewDimension::D2; 4],
                    ),
                ] {
                    let layout = create_bind_group_layout(
                        input_format,
                        output_format,
                        view_dimension,
                        &extras,
                    );
                    let extra_dimensions = extras
                        .iter()
                        .map(|dimension| match dimension {
                            wgpu::TextureViewDimension::D2 => ResourceDimension::D2,
                            wgpu::TextureViewDimension::D3 => ResourceDimension::D3,
                            _ => ResourceDimension::D1,
                        })
                        .collect();
                    bind_group_layouts.insert(
                        BindGroupLayoutKey {
                            dimension,
                            input_format,
                            output_format,
                            extra_dimensions,
                        },
                        layout,
                    );
                }
            }
        }

        Ok(Self {
            context,
            bind_group_layouts,
            pipelines: HashMap::new(),
            mixed_layouts: HashMap::new(),
            mixed_pipelines: HashMap::new(),
            shader_sources: HashMap::new(),
            frames: HashMap::new(),
            free_frames: Vec::new(),
            next_slot_id: 0,
            active_slot_id: None,
            max_in_flight: 3,
            texture_pool: HashMap::new(),
            parameter_pool: HashMap::new(),
            readback_pool: HashMap::new(),
            history_bindings: HashMap::new(),
            storage_runtime: StorageRuntime::new(),
        })
    }

    /// Returns the selected adapter.
    pub fn adapter(&self) -> &wgpu::Adapter {
        self.context.adapter()
    }

    /// Returns the maximum number of frame submissions retained in flight.
    pub const fn max_in_flight(&self) -> usize {
        self.max_in_flight
    }

    /// Sets the maximum number of frame slots retained by the backend.
    pub fn with_max_in_flight(mut self, max_in_flight: usize) -> Result<Self, WgpuBackendError> {
        if max_in_flight == 0 {
            return Err(WgpuBackendError::InvalidMaxInFlight);
        }
        self.max_in_flight = max_in_flight;
        Ok(self)
    }

    /// Binds the newest slot of a persistent history ring to a logical graph texture.
    ///
    /// Binding is copied by handle, so callers may rotate or reset their original history after
    /// a submission has completed and bind the current snapshot on the next frame.
    pub fn bind_history(&mut self, texture: TextureId, history: &GpuHistory) {
        self.history_bindings.insert(texture, history.clone());
    }

    /// Removes a previously registered logical history binding.
    pub fn unbind_history(&mut self, texture: TextureId) {
        self.history_bindings.remove(&texture);
    }

    /// Allocates a persistent GPU history ring independent from transient frame slots.
    pub fn create_history(
        &self,
        descriptor: TextureDesc,
        capacity: usize,
    ) -> Result<GpuHistory, WgpuBackendError> {
        descriptor
            .validate()
            .map_err(WgpuBackendError::InvalidHistoryDescriptor)?;
        if capacity == 0 {
            return Err(WgpuBackendError::InvalidHistoryCapacity);
        }
        if descriptor.dimension == ResourceDimension::D1 {
            return Err(WgpuBackendError::UnsupportedTexture {
                dimension: descriptor.dimension,
                format: descriptor.format,
            });
        }
        let dimension = match descriptor.dimension {
            ResourceDimension::D2 => wgpu::TextureDimension::D2,
            ResourceDimension::D3 => wgpu::TextureDimension::D3,
            ResourceDimension::D1 => unreachable!("validated history dimension"),
        };
        let textures = (0..capacity)
            .map(|_| {
                self.context
                    .device()
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some("motionforge.temporal-history"),
                        size: wgpu::Extent3d {
                            width: descriptor.extent.width,
                            height: descriptor.extent.height,
                            depth_or_array_layers: descriptor.extent.depth,
                        },
                        mip_level_count: descriptor.mip_levels,
                        sample_count: 1,
                        dimension,
                        format: wgpu_texture_format(descriptor.format),
                        usage: wgpu::TextureUsages::TEXTURE_BINDING
                            | wgpu::TextureUsages::STORAGE_BINDING
                            | wgpu::TextureUsages::COPY_DST
                            | wgpu::TextureUsages::COPY_SRC,
                        view_formats: &[],
                    })
            })
            .collect();
        Ok(GpuHistory {
            descriptor,
            textures,
            next_slot: 0,
            latest_slot: None,
            generation: 0,
        })
    }

    /// Copies an active-frame texture into the next persistent history slot.
    pub fn copy_texture_to_history(
        &mut self,
        encoder: &mut WgpuEncoder,
        source: TextureId,
        history: &mut GpuHistory,
    ) -> Result<usize, WgpuBackendError> {
        let slot_id = self.active_slot_id.ok_or(WgpuBackendError::NoActiveFrame)?;
        let resources = self
            .frames
            .get(&slot_id)
            .ok_or(WgpuBackendError::NoActiveFrame)?;
        let source_desc = resources
            .texture_descs
            .get(&source)
            .copied()
            .ok_or(WgpuBackendError::UnknownTexture { texture: source })?;
        if source_desc != history.descriptor {
            return Err(WgpuBackendError::HistoryDescriptorMismatch {
                expected: history.descriptor,
                actual: source_desc,
            });
        }
        let source_texture = resources
            .textures
            .get(&source)
            .ok_or(WgpuBackendError::UnknownTexture { texture: source })?;
        let slot = history.reserve_write_slot();
        let command = encoder
            .command
            .as_mut()
            .ok_or(WgpuBackendError::NoActiveFrame)?;
        command.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: source_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &history.textures[slot],
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: source_desc.extent.width,
                height: source_desc.extent.height,
                depth_or_array_layers: source_desc.extent.depth,
            },
        );
        Ok(slot)
    }

    /// Copies the newest history texture into an active-frame texture before a dispatch.
    pub fn copy_history_to_texture(
        &mut self,
        encoder: &mut WgpuEncoder,
        history: &GpuHistory,
        destination: TextureId,
    ) -> Result<(), WgpuBackendError> {
        let slot = history.latest_slot.ok_or(WgpuBackendError::HistoryEmpty)?;
        let slot_id = self.active_slot_id.ok_or(WgpuBackendError::NoActiveFrame)?;
        let resources = self
            .frames
            .get(&slot_id)
            .ok_or(WgpuBackendError::NoActiveFrame)?;
        let destination_desc = resources.texture_descs.get(&destination).copied().ok_or(
            WgpuBackendError::UnknownTexture {
                texture: destination,
            },
        )?;
        if destination_desc != history.descriptor {
            return Err(WgpuBackendError::HistoryDescriptorMismatch {
                expected: history.descriptor,
                actual: destination_desc,
            });
        }
        let destination_texture =
            resources
                .textures
                .get(&destination)
                .ok_or(WgpuBackendError::UnknownTexture {
                    texture: destination,
                })?;
        let command = encoder
            .command
            .as_mut()
            .ok_or(WgpuBackendError::NoActiveFrame)?;
        command.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &history.textures[slot],
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: destination_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: destination_desc.extent.width,
                height: destination_desc.extent.height,
                depth_or_array_layers: destination_desc.extent.depth,
            },
        );
        Ok(())
    }

    /// Returns the number of physical textures currently retained for the active plan.
    pub fn texture_count(&self) -> usize {
        self.frames
            .values()
            .map(|resources| resources.textures.len())
            .sum()
    }

    /// Returns the number of physical textures available for reuse.
    pub fn pooled_texture_count(&self) -> usize {
        self.texture_pool.values().map(Vec::len).sum()
    }

    /// Returns the number of reusable uniform buffers retained by the backend.
    pub fn pooled_parameter_buffer_count(&self) -> usize {
        self.parameter_pool.values().map(Vec::len).sum()
    }

    /// Registers a custom compute shader using the plan binding contract.
    pub fn register_wgsl(&mut self, shader: &str, source: impl Into<String>) {
        self.shader_sources.insert(shader.to_owned(), source.into());
        self.pipelines
            .retain(|key, _| key.shader.as_str() != shader);
    }

    /// Reads a packed texture after its submission has completed.
    pub fn readback(
        &mut self,
        texture: TextureId,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, WgpuBackendError> {
        self.readback_rgba8(texture, width, height)
    }

    /// Reads an RGBA8 texture after its submission has completed.
    pub fn readback_rgba8(
        &mut self,
        texture: TextureId,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, WgpuBackendError> {
        let mut ticket = self.begin_readback_rgba8(texture, width, height)?;
        loop {
            self.context
                .device()
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .map_err(|error| WgpuBackendError::Poll(error.to_string()))?;
            if let Some(output) = self.poll_readback(&mut ticket)? {
                drop(ticket);
                self.recycle_textures();
                return Ok(output);
            }
        }
    }

    /// Reads an RGBA32Float texture after its submission has completed.
    pub fn readback_rgba32_float(
        &mut self,
        texture: TextureId,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, WgpuBackendError> {
        let mut ticket = self.begin_readback_rgba32_float(texture, width, height)?;
        loop {
            self.context
                .device()
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .map_err(|error| WgpuBackendError::Poll(error.to_string()))?;
            if let Some(output) = self.poll_readback(&mut ticket)? {
                drop(ticket);
                self.recycle_textures();
                return Ok(output);
            }
        }
    }

    /// Reads an RGBA8 3D texture after its submission has completed.
    pub fn readback_rgba8_3d(
        &mut self,
        texture: TextureId,
        width: u32,
        height: u32,
        depth: u32,
    ) -> Result<Vec<u8>, WgpuBackendError> {
        let mut ticket = self.begin_readback_rgba8_3d(texture, width, height, depth)?;
        loop {
            self.context
                .device()
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .map_err(|error| WgpuBackendError::Poll(error.to_string()))?;
            if let Some(output) = self.poll_readback(&mut ticket)? {
                drop(ticket);
                self.recycle_textures();
                return Ok(output);
            }
        }
    }

    /// Starts copying a packed texture into a persistently owned staging buffer.
    pub fn begin_readback(
        &mut self,
        texture: TextureId,
        width: u32,
        height: u32,
    ) -> Result<ReadbackTicket, WgpuBackendError> {
        self.begin_readback_rgba8(texture, width, height)
    }

    /// Executes a plan and appends its readback copy to the same command submission.
    pub fn execute_with_readback(
        &mut self,
        frame: &FrameDesc,
        plan: &RenderPlan,
        texture: TextureId,
        width: u32,
        height: u32,
    ) -> Result<(WgpuSubmission, ReadbackTicket), WgpuBackendError> {
        let mut encoder = <Self as Backend>::begin_frame(self, frame)?;
        if let Err(error) = <Self as Backend>::execute_plan(self, plan, &mut encoder) {
            <Self as Backend>::abort(self, encoder);
            return Err(error);
        }
        let (mut ticket, layout) =
            match self.prepare_readback_for_slot(encoder.slot_id, texture, width, height, 1) {
                Ok(prepared) => prepared,
                Err(error) => {
                    <Self as Backend>::abort(self, encoder);
                    return Err(error);
                }
            };
        if let Err(error) = self.append_readback_copy(
            &mut encoder,
            texture,
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            layout,
            &ticket,
        ) {
            <Self as Backend>::abort(self, encoder);
            return Err(error);
        }
        let submission = <Self as Backend>::submit(self, encoder)?;
        self.arm_readback(&mut ticket);
        Ok((submission, ticket))
    }

    /// Starts copying an RGBA8 texture into a persistently owned staging buffer.
    pub fn begin_readback_rgba8(
        &mut self,
        texture: TextureId,
        width: u32,
        height: u32,
    ) -> Result<ReadbackTicket, WgpuBackendError> {
        self.begin_readback_rgba8_3d(texture, width, height, 1)
    }

    /// Starts copying an RGBA32Float texture into a staging buffer.
    pub fn begin_readback_rgba32_float(
        &mut self,
        texture: TextureId,
        width: u32,
        height: u32,
    ) -> Result<ReadbackTicket, WgpuBackendError> {
        self.begin_readback_for_slot(
            self.active_slot_id.ok_or(WgpuBackendError::NoActiveFrame)?,
            texture,
            width,
            height,
            1,
        )
    }

    /// Starts copying an RGBA8 3D texture into a persistently owned staging buffer.
    pub fn begin_readback_rgba8_3d(
        &mut self,
        texture: TextureId,
        width: u32,
        height: u32,
        depth: u32,
    ) -> Result<ReadbackTicket, WgpuBackendError> {
        let slot_id = self.active_slot_id.ok_or(WgpuBackendError::NoActiveFrame)?;
        self.begin_readback_for_slot(slot_id, texture, width, height, depth)
    }

    /// Starts a readback for a specific submitted frame without waiting for it.
    pub fn begin_readback_for_submission(
        &mut self,
        submission: &WgpuSubmission,
        texture: TextureId,
        width: u32,
        height: u32,
    ) -> Result<ReadbackTicket, WgpuBackendError> {
        self.begin_readback_for_slot(submission.slot_id, texture, width, height, 1)
    }

    /// Starts an RGBA32Float readback for a specific submitted frame without waiting for it.
    pub fn begin_readback_rgba32_float_for_submission(
        &mut self,
        submission: &WgpuSubmission,
        texture: TextureId,
        width: u32,
        height: u32,
    ) -> Result<ReadbackTicket, WgpuBackendError> {
        self.begin_readback_for_slot(submission.slot_id, texture, width, height, 1)
    }

    /// Starts a layered readback for a specific submitted frame without waiting for it.
    pub fn begin_readback_for_submission_3d(
        &mut self,
        submission: &WgpuSubmission,
        texture: TextureId,
        width: u32,
        height: u32,
        depth: u32,
    ) -> Result<ReadbackTicket, WgpuBackendError> {
        self.begin_readback_for_slot(submission.slot_id, texture, width, height, depth)
    }

    fn begin_readback_for_slot(
        &mut self,
        slot_id: u64,
        texture: TextureId,
        width: u32,
        height: u32,
        depth: u32,
    ) -> Result<ReadbackTicket, WgpuBackendError> {
        let (mut ticket, layout) =
            self.prepare_readback_for_slot(slot_id, texture, width, height, depth)?;
        let resources = self
            .frames
            .get(&slot_id)
            .ok_or(WgpuBackendError::NoActiveFrame)?;
        let source = resources
            .textures
            .get(&texture)
            .ok_or(WgpuBackendError::UnknownTexture { texture })?;
        let buffer = ticket
            .buffer
            .as_ref()
            .expect("prepared readback owns its buffer");
        let mut encoder =
            self.context
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("motionforge.plan.readback.encoder"),
                });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: source,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo { buffer, layout },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: depth,
            },
        );
        self.context.queue().submit([encoder.finish()]);
        self.arm_readback(&mut ticket);
        Ok(ticket)
    }

    fn prepare_readback_for_slot(
        &mut self,
        slot_id: u64,
        texture: TextureId,
        width: u32,
        height: u32,
        depth: u32,
    ) -> Result<(ReadbackTicket, wgpu::TexelCopyBufferLayout), WgpuBackendError> {
        let desc = self
            .frames
            .get(&slot_id)
            .and_then(|resources| resources.texture_descs.get(&texture))
            .copied()
            .ok_or(WgpuBackendError::UnknownTexture { texture })?;
        if (width, height, depth) != (desc.extent.width, desc.extent.height, desc.extent.depth) {
            return Err(WgpuBackendError::ReadbackExtent {
                texture,
                expected: desc.extent,
                actual: motionforge_core::Extent::new_3d(width, height, depth),
            });
        }
        let bytes_per_texel = desc.format.bytes_per_texel();
        let bytes_per_row = width
            .checked_mul(bytes_per_texel as u32)
            .ok_or(WgpuBackendError::ReadbackTooLarge { texture })?;
        let device = self.context.device();
        let padded_bytes_per_row = bytes_per_row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer_size = padded_bytes_per_row as u64 * height as u64 * depth as u64;
        let readback = self
            .readback_pool
            .get_mut(&buffer_size)
            .and_then(Vec::pop)
            .unwrap_or_else(|| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("motionforge.plan.readback"),
                    size: buffer_size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                })
            });
        let resources = self
            .frames
            .get(&slot_id)
            .ok_or(WgpuBackendError::NoActiveFrame)?;
        resources.readback_leases.fetch_add(1, Ordering::AcqRel);
        let (sender, receiver) = std::sync::mpsc::channel();
        Ok((
            ReadbackTicket {
                buffer: Some(readback),
                map_sender: Some(sender),
                receiver,
                width,
                height,
                depth,
                padded_bytes_per_row,
                bytes_per_texel,
                buffer_size,
                readback_leases: Arc::clone(&resources.readback_leases),
                lease_released: false,
            },
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(height),
            },
        ))
    }

    fn arm_readback(&self, ticket: &mut ReadbackTicket) {
        let sender = ticket
            .map_sender
            .take()
            .expect("readback ticket is armed once");
        ticket
            .buffer
            .as_ref()
            .expect("readback ticket owns its buffer")
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
    }

    fn append_readback_copy(
        &self,
        encoder: &mut WgpuEncoder,
        texture: TextureId,
        extent: wgpu::Extent3d,
        layout: wgpu::TexelCopyBufferLayout,
        ticket: &ReadbackTicket,
    ) -> Result<(), WgpuBackendError> {
        let resources = self
            .frames
            .get(&encoder.slot_id)
            .ok_or(WgpuBackendError::NoActiveFrame)?;
        let source = resources
            .textures
            .get(&texture)
            .ok_or(WgpuBackendError::UnknownTexture { texture })?;
        let buffer = ticket
            .buffer
            .as_ref()
            .expect("prepared readback owns its buffer");
        let command = encoder
            .command
            .as_mut()
            .ok_or(WgpuBackendError::NoActiveFrame)?;
        command.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: source,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo { buffer, layout },
            extent,
        );
        Ok(())
    }

    /// Polls a readback without blocking and returns pixels only when mapping completed.
    pub fn poll_readback(
        &mut self,
        ticket: &mut ReadbackTicket,
    ) -> Result<Option<Vec<u8>>, WgpuBackendError> {
        let mut output = Vec::new();
        if self.poll_readback_into(ticket, &mut output)? {
            Ok(Some(output))
        } else {
            Ok(None)
        }
    }

    /// Polls a readback and writes tightly packed pixels into caller-owned storage.
    pub fn poll_readback_into(
        &mut self,
        ticket: &mut ReadbackTicket,
        output: &mut Vec<u8>,
    ) -> Result<bool, WgpuBackendError> {
        self.context
            .device()
            .poll(wgpu::PollType::Poll)
            .map_err(|error| WgpuBackendError::Poll(error.to_string()))?;
        match ticket.receiver.try_recv() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => return Err(WgpuBackendError::Map(error.to_string())),
            Err(std::sync::mpsc::TryRecvError::Empty) => return Ok(false),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                return Err(WgpuBackendError::Map("readback callback was lost".into()));
            }
        }

        let buffer = ticket
            .buffer
            .as_ref()
            .expect("completed readback ticket still owns its buffer");
        let slice = buffer.slice(..);
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| WgpuBackendError::Map(error.to_string()))?;
        let width = ticket.width;
        let height = ticket.height;
        let depth = ticket.depth;
        let padded_bytes_per_row = ticket.padded_bytes_per_row;
        let layer_stride = padded_bytes_per_row as usize * height as usize;
        let row_stride = width as usize * ticket.bytes_per_texel;
        let output_size =
            width as usize * height as usize * depth as usize * ticket.bytes_per_texel;
        output.clear();
        output.resize(output_size, 0);
        for layer in 0..depth as usize {
            for row in 0..height as usize {
                let source_start = layer * layer_stride + row * padded_bytes_per_row as usize;
                let target_start = layer * height as usize * row_stride + row * row_stride;
                output[target_start..target_start + row_stride]
                    .copy_from_slice(&mapped[source_start..source_start + row_stride]);
            }
        }
        drop(mapped);
        let buffer = ticket
            .buffer
            .take()
            .expect("completed readback ticket still owns its buffer");
        buffer.unmap();
        self.readback_pool
            .entry(ticket.buffer_size)
            .or_default()
            .push(buffer);
        if !ticket.lease_released {
            ticket.readback_leases.fetch_sub(1, Ordering::AcqRel);
            ticket.lease_released = true;
        }
        Ok(true)
    }

    fn ensure_pipeline(
        &mut self,
        shader: &motionforge_gpu::ShaderId,
        plan_source: Option<&str>,
        dimension: ResourceDimension,
        input_format: PixelFormat,
        output_format: PixelFormat,
        extra_dimensions: &[ResourceDimension],
    ) -> Result<&wgpu::ComputePipeline, WgpuBackendError> {
        let builtin = match shader.as_str() {
            "motionforge.gaussian.horizontal" => Some(GAUSSIAN_HORIZONTAL_WGSL),
            "motionforge.gaussian.vertical" => Some(GAUSSIAN_VERTICAL_WGSL),
            "motionforge.sobel.gradient" => Some(SOBEL_WGSL),
            _ => None,
        };
        let source = self
            .shader_sources
            .get(shader.as_str())
            .map(String::as_str)
            .or(plan_source)
            .or(builtin)
            .ok_or_else(|| WgpuBackendError::UnknownShader(shader.as_str().to_owned()))?;
        let mut source_hasher = std::collections::hash_map::DefaultHasher::new();
        source.hash(&mut source_hasher);
        output_format.hash(&mut source_hasher);
        let pipeline_key = ComputePipelineCacheKey {
            shader: shader.clone(),
            dimension,
            input_format,
            output_format,
            extra_dimensions: extra_dimensions.to_vec(),
            source_hash: source_hasher.finish(),
        };
        if !self.pipelines.contains_key(&pipeline_key) {
            let source = match output_format {
                PixelFormat::Rgba8 | PixelFormat::Rgba16 => source.to_owned(),
                PixelFormat::Rgba16Float => source.replace("rgba8unorm", "rgba16float"),
                PixelFormat::Rgba32Float => source.replace("rgba8unorm", "rgba32float"),
            };
            let device = self.context.device();
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(shader.as_str()),
                source: wgpu::ShaderSource::Wgsl(source.as_str().into()),
            });
            let bind_group_layout = self
                .bind_group_layouts
                .get(&BindGroupLayoutKey {
                    dimension,
                    input_format,
                    output_format,
                    extra_dimensions: extra_dimensions.to_vec(),
                })
                .ok_or(WgpuBackendError::UnsupportedTexture {
                    dimension,
                    format: output_format,
                })?;
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("motionforge.plan.pipeline-layout"),
                bind_group_layouts: &[Some(bind_group_layout)],
                immediate_size: 0,
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(shader.as_str()),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            self.pipelines.insert(pipeline_key.clone(), pipeline);
        }
        Ok(self
            .pipelines
            .get(&pipeline_key)
            .expect("pipeline inserted before lookup"))
    }

    fn create_texture(&mut self, desc: TextureDesc) -> Result<wgpu::Texture, WgpuBackendError> {
        if !matches!(
            desc.dimension,
            ResourceDimension::D2 | ResourceDimension::D3
        ) || desc.mip_levels != 1
            || desc.array_layers != 1
        {
            return Err(WgpuBackendError::UnsupportedTexture {
                dimension: desc.dimension,
                format: desc.format,
            });
        }
        if let Some(texture) = self.texture_pool.get_mut(&desc).and_then(Vec::pop) {
            return Ok(texture);
        }
        Ok(self
            .context
            .device()
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("motionforge.plan.texture"),
                size: wgpu::Extent3d {
                    width: desc.extent.width,
                    height: desc.extent.height,
                    depth_or_array_layers: desc.extent.depth,
                },
                mip_level_count: desc.mip_levels,
                sample_count: 1,
                dimension: match desc.dimension {
                    ResourceDimension::D2 => wgpu::TextureDimension::D2,
                    ResourceDimension::D3 => wgpu::TextureDimension::D3,
                    ResourceDimension::D1 => unreachable!("validated unsupported 1D texture"),
                },
                format: wgpu_texture_format(desc.format),
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            }))
    }

    fn recycle_textures(&mut self) {
        let Some(slot_id) = self.active_slot_id else {
            return;
        };
        if let Some(resources) = self.frames.get_mut(&slot_id) {
            resources.completed = true;
        }
        self.recycle_slot(slot_id);
    }

    fn recycle_slot(&mut self, slot_id: u64) {
        let Some(resources) = self.frames.get(&slot_id) else {
            return;
        };
        if !resources.completed || resources.readback_leases.load(Ordering::Acquire) != 0 {
            return;
        }
        let Some(mut resources) = self.frames.remove(&slot_id) else {
            return;
        };
        for (id, texture) in resources.textures.drain() {
            if !resources.persistent_textures.contains(&id)
                && let Some(desc) = resources.texture_descs.get(&id)
            {
                self.texture_pool.entry(*desc).or_default().push(texture);
            }
        }
        for (id, buffer) in resources.buffers.drain() {
            if let Some(desc) = resources.buffer_descs.get(&id) {
                self.recycle_graph_buffer(*desc, buffer);
            }
        }
        for (size, buffer) in resources.parameter_buffers.drain(..) {
            self.parameter_pool.entry(size).or_default().push(buffer);
        }
        resources.views.clear();
        resources.texture_descs.clear();
        resources.buffer_descs.clear();
        resources.persistent_textures.clear();
        resources.completed = false;
        self.free_frames.push(resources);
        if self.active_slot_id == Some(slot_id) {
            self.active_slot_id = None;
        }
    }

    fn mark_submission_complete(&mut self, slot_id: u64) {
        if let Some(resources) = self.frames.get_mut(&slot_id) {
            resources.completed = true;
        }
        self.recycle_slot(slot_id);
    }
}

impl Backend for WgpuBackend {
    type Error = WgpuBackendError;
    type Encoder = WgpuEncoder;
    type Submission = WgpuSubmission;

    fn capabilities(&self) -> motionforge_gpu::BackendCapabilities {
        const DIMENSIONS: &[ResourceDimension] = &[ResourceDimension::D2, ResourceDimension::D3];
        const FORMATS: &[PixelFormat] = &[
            PixelFormat::Rgba8,
            PixelFormat::Rgba16,
            PixelFormat::Rgba16Float,
            PixelFormat::Rgba32Float,
        ];
        motionforge_gpu::BackendCapabilities {
            dimensions: DIMENSIONS,
            formats: FORMATS,
            max_additional_sampled_resources: 4,
            supports_native_shaders: false,
        }
    }

    fn begin_frame(&mut self, frame: &FrameDesc) -> Result<Self::Encoder, Self::Error> {
        frame.validate().map_err(WgpuBackendError::InvalidFrame)?;
        let completed = self
            .frames
            .iter()
            .filter_map(|(slot_id, resources)| resources.completed.then_some(*slot_id))
            .collect::<Vec<_>>();
        for slot_id in completed {
            self.recycle_slot(slot_id);
        }
        if self.frames.len() >= self.max_in_flight {
            return Err(WgpuBackendError::TooManyInFlightFrames {
                limit: self.max_in_flight,
            });
        }
        let slot_id = self.next_slot_id;
        self.next_slot_id = self.next_slot_id.wrapping_add(1);
        let resources = self.free_frames.pop().unwrap_or_else(|| FrameResources {
            textures: HashMap::new(),
            buffers: HashMap::new(),
            buffer_descs: HashMap::new(),
            views: HashMap::new(),
            texture_descs: HashMap::new(),
            persistent_textures: std::collections::HashSet::new(),
            parameter_buffers: Vec::new(),
            readback_leases: Arc::new(AtomicUsize::new(0)),
            completed: false,
        });
        self.frames.insert(slot_id, resources);
        self.active_slot_id = Some(slot_id);
        Ok(WgpuEncoder {
            slot_id,
            command: Some(self.context.device().create_command_encoder(
                &wgpu::CommandEncoderDescriptor {
                    label: Some("motionforge.plan.encoder"),
                },
            )),
        })
    }

    fn execute_plan(
        &mut self,
        plan: &RenderPlan,
        encoder: &mut Self::Encoder,
    ) -> Result<(), Self::Error> {
        let slot_id = encoder.slot_id;
        if !self.frames.contains_key(&slot_id) {
            return Err(WgpuBackendError::NoActiveFrame);
        }
        for resource in plan.textures() {
            let persistent = plan.is_history_texture(resource.id);
            let texture = if persistent {
                let history = self.history_bindings.get(&resource.id).ok_or(
                    WgpuBackendError::UnboundHistory {
                        texture: resource.id,
                    },
                )?;
                if history.descriptor != resource.desc {
                    return Err(WgpuBackendError::HistoryDescriptorMismatch {
                        expected: resource.desc,
                        actual: history.descriptor,
                    });
                }
                let slot = history.latest_slot.ok_or(WgpuBackendError::HistoryEmpty)?;
                history.textures[slot].clone()
            } else {
                self.create_texture(resource.desc)?
            };
            let resources = self
                .frames
                .get_mut(&slot_id)
                .expect("frame slot validated before resource allocation");
            resources.textures.insert(resource.id, texture);
            let view = resources
                .textures
                .get(&resource.id)
                .expect("texture was inserted")
                .create_view(&wgpu::TextureViewDescriptor::default());
            resources.views.insert(resource.id, view);
            resources.texture_descs.insert(resource.id, resource.desc);
            if persistent {
                resources.persistent_textures.insert(resource.id);
            }
        }

        for resource in plan.buffers() {
            let buffer = self.create_graph_buffer(resource.desc)?;
            let resources = self
                .frames
                .get_mut(&slot_id)
                .expect("frame slot validated before buffer allocation");
            resources.buffers.insert(resource.id, buffer);
            resources.buffer_descs.insert(resource.id, resource.desc);
        }

        for pass in plan.passes() {
            match pass {
                Pass::Upload { texture, data } => {
                    let target = self
                        .frames
                        .get(&slot_id)
                        .and_then(|resources| resources.textures.get(texture))
                        .ok_or(WgpuBackendError::UnknownTexture { texture: *texture })?;
                    let desc = plan_texture(plan, *texture)?.desc;
                    self.context.queue().write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: target,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        data,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(
                                desc.extent.width * desc.format.bytes_per_texel() as u32,
                            ),
                            rows_per_image: Some(desc.extent.height),
                        },
                        wgpu::Extent3d {
                            width: desc.extent.width,
                            height: desc.extent.height,
                            depth_or_array_layers: desc.extent.depth,
                        },
                    );
                }
                Pass::Compute(compute) => {
                    if compute.reads.is_empty()
                        || compute.reads.len() > 5
                        || compute.writes.len() != 1
                    {
                        return Err(WgpuBackendError::UnsupportedPass {
                            label: compute.label.clone(),
                        });
                    }
                    let (input_view, output_view) = self
                        .frames
                        .get(&slot_id)
                        .and_then(|resources| {
                            Some((
                                resources.views.get(&compute.reads[0])?.clone(),
                                resources.views.get(&compute.writes[0])?.clone(),
                            ))
                        })
                        .ok_or(WgpuBackendError::UnknownTexture {
                            texture: compute.reads[0],
                        })?;
                    let input_desc = plan_texture(plan, compute.reads[0])?.desc;
                    let output_desc = plan_texture(plan, compute.writes[0])?.desc;
                    if input_desc.dimension != output_desc.dimension {
                        return Err(WgpuBackendError::UnsupportedPass {
                            label: compute.label.clone(),
                        });
                    }
                    let extra_descriptors = compute
                        .reads
                        .iter()
                        .skip(1)
                        .map(|texture| plan_texture(plan, *texture))
                        .collect::<Result<Vec<_>, _>>()?;
                    let extra_dimensions = extra_descriptors
                        .iter()
                        .map(|resource| resource.desc.dimension)
                        .collect::<Vec<_>>();
                    if extra_descriptors
                        .iter()
                        .any(|resource| resource.desc.format != input_desc.format)
                    {
                        return Err(WgpuBackendError::UnsupportedPass {
                            label: compute.label.clone(),
                        });
                    }
                    let supported_extra_layout = match input_desc.dimension {
                        ResourceDimension::D2 if extra_dimensions.is_empty() => true,
                        ResourceDimension::D3 if extra_dimensions.is_empty() => true,
                        ResourceDimension::D2
                            if extra_dimensions.len() == 1
                                && matches!(
                                    extra_dimensions[0],
                                    ResourceDimension::D2 | ResourceDimension::D3
                                ) =>
                        {
                            true
                        }
                        ResourceDimension::D2
                            if !extra_dimensions.is_empty()
                                && extra_dimensions.len() <= 4
                                && extra_dimensions
                                    .iter()
                                    .all(|dimension| *dimension == ResourceDimension::D2) =>
                        {
                            true
                        }
                        _ => false,
                    };
                    if !supported_extra_layout {
                        return Err(WgpuBackendError::UnsupportedPass {
                            label: compute.label.clone(),
                        });
                    }
                    let plan_source = plan.shader_source(&compute.shader);
                    let pipeline = self
                        .ensure_pipeline(
                            &compute.shader,
                            plan_source,
                            input_desc.dimension,
                            input_desc.format,
                            output_desc.format,
                            &extra_dimensions,
                        )?
                        .clone();
                    let parameter_size = aligned_uniform_size(compute.parameters.len());
                    let parameters = self
                        .parameter_pool
                        .get_mut(&parameter_size)
                        .and_then(Vec::pop)
                        .unwrap_or_else(|| {
                            self.context
                                .device()
                                .create_buffer(&wgpu::BufferDescriptor {
                                    label: Some("motionforge.plan.parameters"),
                                    size: parameter_size as u64,
                                    usage: wgpu::BufferUsages::UNIFORM
                                        | wgpu::BufferUsages::COPY_DST,
                                    mapped_at_creation: false,
                                })
                        });
                    self.context
                        .queue()
                        .write_buffer(&parameters, 0, &compute.parameters);
                    self.frames
                        .get_mut(&slot_id)
                        .expect("frame slot validated before parameter allocation")
                        .parameter_buffers
                        .push((parameter_size, parameters));
                    let parameters = self
                        .frames
                        .get(&slot_id)
                        .and_then(|resources| resources.parameter_buffers.last())
                        .map(|(_, buffer)| buffer)
                        .expect("parameter buffer was retained for the frame");
                    let extra_views = compute
                        .reads
                        .iter()
                        .skip(1)
                        .map(|texture| {
                            self.frames
                                .get(&slot_id)
                                .and_then(|resources| resources.views.get(texture))
                                .cloned()
                                .expect("validated extra texture")
                        })
                        .collect::<Vec<_>>();
                    let mut binding_entries = vec![
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&input_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&output_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: parameters.as_entire_binding(),
                        },
                    ];
                    binding_entries.extend(extra_views.iter().enumerate().map(|(index, view)| {
                        wgpu::BindGroupEntry {
                            binding: 3 + index as u32,
                            resource: wgpu::BindingResource::TextureView(view),
                        }
                    }));
                    let bindings =
                        self.context
                            .device()
                            .create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some(&compute.label),
                                layout: self
                                    .bind_group_layouts
                                    .get(&BindGroupLayoutKey {
                                        dimension: input_desc.dimension,
                                        input_format: input_desc.format,
                                        output_format: output_desc.format,
                                        extra_dimensions: extra_dimensions.clone(),
                                    })
                                    .ok_or(WgpuBackendError::UnsupportedTexture {
                                        dimension: input_desc.dimension,
                                        format: output_desc.format,
                                    })?,
                                entries: &binding_entries,
                            });
                    let command = encoder
                        .command
                        .as_mut()
                        .ok_or(WgpuBackendError::NoActiveFrame)?;
                    let mut compute_pass =
                        command.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some(&compute.label),
                            timestamp_writes: None,
                        });
                    compute_pass.set_pipeline(&pipeline);
                    compute_pass.set_bind_group(0, &bindings, &[]);
                    compute_pass.dispatch_workgroups(
                        compute.workgroups[0],
                        compute.workgroups[1],
                        compute.workgroups[2],
                    );
                }
                Pass::MixedCompute(compute) => {
                    let source = plan
                        .shader_source(&compute.shader)
                        .map(str::to_owned)
                        .or_else(|| self.shader_sources.get(compute.shader.as_str()).cloned())
                        .ok_or_else(|| {
                            WgpuBackendError::UnknownShader(compute.shader.as_str().to_owned())
                        })?;
                    let resources = self
                        .frames
                        .get(&slot_id)
                        .ok_or(WgpuBackendError::NoActiveFrame)?
                        .clone();
                    self.encode_graph_mixed_compute(encoder, compute, &source, &resources)?;
                }
                Pass::BufferUpload { .. } => {
                    let (buffer, data) = match pass {
                        Pass::BufferUpload { buffer, data } => (*buffer, data),
                        _ => unreachable!(),
                    };
                    let target = self
                        .frames
                        .get(&slot_id)
                        .and_then(|resources| resources.buffers.get(&buffer))
                        .ok_or(WgpuBackendError::UnknownBuffer { buffer })?;
                    self.context.queue().write_buffer(target, 0, data);
                }
                Pass::BufferCompute(compute) => {
                    let buffers = self
                        .frames
                        .get(&slot_id)
                        .ok_or(WgpuBackendError::NoActiveFrame)?
                        .buffers
                        .clone();
                    let source = plan
                        .shader_source(&compute.shader)
                        .map(str::to_owned)
                        .or_else(|| self.shader_sources.get(compute.shader.as_str()).cloned());
                    self.encode_graph_buffer_compute(
                        encoder,
                        compute,
                        source.as_deref(),
                        &buffers,
                    )?;
                }
                Pass::ExternalInference(inference) => {
                    return Err(WgpuBackendError::UnsupportedPass {
                        label: format!(
                            "external inference {} requires G1 segmented execution",
                            inference.label
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    fn submit(&mut self, encoder: Self::Encoder) -> Result<Self::Submission, Self::Error> {
        let WgpuEncoder {
            slot_id,
            mut command,
        } = encoder;
        let command = command.take().ok_or(WgpuBackendError::NoActiveFrame)?;
        self.context.queue().submit([command.finish()]);
        let (sender, receiver) = std::sync::mpsc::channel();
        self.context.queue().on_submitted_work_done(move || {
            let _ = sender.send(());
        });
        Ok(WgpuSubmission { receiver, slot_id })
    }

    fn poll_submission(
        &mut self,
        submission: &mut Self::Submission,
    ) -> Result<SubmissionStatus, Self::Error> {
        self.context
            .device()
            .poll(wgpu::PollType::Poll)
            .map_err(|error| WgpuBackendError::Poll(error.to_string()))?;
        match submission.receiver.try_recv() {
            Ok(()) => {
                self.mark_submission_complete(submission.slot_id);
                Ok(SubmissionStatus::Ready)
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => Ok(SubmissionStatus::Pending),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                Err(WgpuBackendError::SubmissionLost)
            }
        }
    }

    fn abort(&mut self, encoder: Self::Encoder) {
        if let Some(resources) = self.frames.get_mut(&encoder.slot_id) {
            resources.completed = true;
        }
        self.recycle_slot(encoder.slot_id);
    }
}

trait MixedComputeSupport {
    fn encode_graph_mixed_compute(
        &mut self,
        encoder: &mut WgpuEncoder,
        pass: &MixedComputePass,
        source: &str,
        resources: &FrameResources,
    ) -> Result<(), WgpuBackendError>;
}

impl MixedComputeSupport for WgpuBackend {
    fn encode_graph_mixed_compute(
        &mut self,
        encoder: &mut WgpuEncoder,
        pass: &MixedComputePass,
        source: &str,
        resources: &FrameResources,
    ) -> Result<(), WgpuBackendError> {
        let input_format = pass
            .reads
            .first()
            .and_then(|texture| resources.texture_descs.get(texture))
            .map(|desc| desc.format);
        let output_format = pass
            .writes
            .first()
            .and_then(|texture| resources.texture_descs.get(texture))
            .map(|desc| desc.format);
        let access = pass
            .buffer_bindings
            .iter()
            .map(|binding| binding.access)
            .collect::<Vec<_>>();
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        source.hash(&mut hasher);
        let key = MixedPipelineCacheKey {
            shader: pass.shader.clone(),
            input_format,
            output_format,
            buffer_access: access.clone(),
            has_parameters: !pass.parameters.is_empty(),
            source_hash: hasher.finish(),
        };
        let layout_key = (
            input_format,
            output_format,
            access.clone(),
            !pass.parameters.is_empty(),
        );
        if !self.mixed_layouts.contains_key(&layout_key) {
            let mut entries = Vec::new();
            if let Some(format) = input_format {
                entries.push(wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu_sample_type(format),
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                });
            }
            if let Some(format) = output_format {
                entries.push(wgpu::BindGroupLayoutEntry {
                    binding: pass.reads.len() as u32,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu_texture_format(format),
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                });
            }
            let buffer_start = (pass.reads.len() + pass.writes.len()) as u32;
            for (index, binding) in access.iter().enumerate() {
                entries.push(wgpu::BindGroupLayoutEntry {
                    binding: buffer_start + index as u32,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage {
                            read_only: matches!(binding, Access::Read),
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                });
            }
            if !pass.parameters.is_empty() {
                entries.push(wgpu::BindGroupLayoutEntry {
                    binding: buffer_start + access.len() as u32,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                });
            }
            let layout =
                self.context
                    .device()
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("motionforge.mixed.bindings"),
                        entries: &entries,
                    });
            self.mixed_layouts.insert(layout_key.clone(), layout);
        }
        if !self.mixed_pipelines.contains_key(&key) {
            let module = self
                .context
                .device()
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(&pass.label),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
            let layout = self
                .mixed_layouts
                .get(&layout_key)
                .expect("mixed layout inserted before pipeline creation");
            let pipeline_layout =
                self.context
                    .device()
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("motionforge.mixed.pipeline-layout"),
                        bind_group_layouts: &[Some(layout)],
                        immediate_size: 0,
                    });
            let pipeline =
                self.context
                    .device()
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(&pass.label),
                        layout: Some(&pipeline_layout),
                        module: &module,
                        entry_point: Some("main"),
                        compilation_options: Default::default(),
                        cache: None,
                    });
            self.mixed_pipelines.insert(key.clone(), pipeline);
        }
        let parameter = if pass.parameters.is_empty() {
            None
        } else {
            let size = aligned_uniform_size(pass.parameters.len());
            let buffer = self
                .parameter_pool
                .get_mut(&size)
                .and_then(Vec::pop)
                .unwrap_or_else(|| {
                    self.context
                        .device()
                        .create_buffer(&wgpu::BufferDescriptor {
                            label: Some("motionforge.mixed.parameters"),
                            size: size as u64,
                            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        })
                });
            self.context
                .queue()
                .write_buffer(&buffer, 0, &pass.parameters);
            Some(buffer)
        };
        let mut entries = Vec::new();
        if let Some(texture) = pass.reads.first() {
            let view = resources
                .views
                .get(texture)
                .ok_or(WgpuBackendError::UnknownTexture { texture: *texture })?;
            entries.push(wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(view),
            });
        }
        if let Some(texture) = pass.writes.first() {
            let view = resources
                .views
                .get(texture)
                .ok_or(WgpuBackendError::UnknownTexture { texture: *texture })?;
            entries.push(wgpu::BindGroupEntry {
                binding: pass.reads.len() as u32,
                resource: wgpu::BindingResource::TextureView(view),
            });
        }
        let buffer_start = (pass.reads.len() + pass.writes.len()) as u32;
        for (index, binding) in pass.buffer_bindings.iter().enumerate() {
            let buffer =
                resources
                    .buffers
                    .get(&binding.buffer)
                    .ok_or(WgpuBackendError::UnknownBuffer {
                        buffer: binding.buffer,
                    })?;
            entries.push(wgpu::BindGroupEntry {
                binding: buffer_start + index as u32,
                resource: buffer.as_entire_binding(),
            });
        }
        if let Some(parameter) = parameter.as_ref() {
            entries.push(wgpu::BindGroupEntry {
                binding: buffer_start + pass.buffer_bindings.len() as u32,
                resource: parameter.as_entire_binding(),
            });
        }
        let layout = self
            .mixed_layouts
            .get(&layout_key)
            .expect("mixed layout inserted before bind group creation");
        let bind_group = self
            .context
            .device()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&pass.label),
                layout,
                entries: &entries,
            });
        let pipeline = self
            .mixed_pipelines
            .get(&key)
            .expect("mixed pipeline inserted before dispatch");
        let command = encoder
            .command
            .as_mut()
            .ok_or(WgpuBackendError::NoActiveFrame)?;
        let mut compute = command.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(&pass.label),
            timestamp_writes: None,
        });
        compute.set_pipeline(pipeline);
        compute.set_bind_group(0, &bind_group, &[]);
        compute.dispatch_workgroups(pass.workgroups[0], pass.workgroups[1], pass.workgroups[2]);
        Ok(())
    }
}

#[cfg(test)]
#[path = "backend_tests.rs"]
mod tests;
