use crate::GraphicsContext;
use motionforge_algorithms::{GAUSSIAN_HORIZONTAL_WGSL, GAUSSIAN_VERTICAL_WGSL, SOBEL_WGSL};
use motionforge_core::{
    FrameDesc, PixelFormat, ResourceDimension, TemporalFrameAction, TemporalRequirements,
    TemporalScheduleError, TemporalScheduler, TextureDesc, TimelineError,
};
use motionforge_gpu::{Backend, Pass, RenderPlan, ShaderId, SubmissionStatus, TextureId};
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
    receiver: std::sync::mpsc::Receiver<()>,
    slot_id: u64,
}

/// Commands recorded for one in-flight frame.
pub struct WgpuEncoder {
    slot_id: u64,
    command: Option<wgpu::CommandEncoder>,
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

struct FrameResources {
    textures: HashMap<TextureId, wgpu::Texture>,
    texture_descs: HashMap<TextureId, TextureDesc>,
    persistent_textures: std::collections::HashSet<TextureId>,
    parameter_buffers: Vec<(usize, wgpu::Buffer)>,
    readback_leases: Arc<AtomicUsize>,
    completed: bool,
}

/// An in-flight packed texture readback.
pub struct ReadbackTicket {
    buffer: wgpu::Buffer,
    receiver: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    width: u32,
    height: u32,
    depth: u32,
    padded_bytes_per_row: u32,
    bytes_per_texel: usize,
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
    context: GraphicsContext,
    bind_group_layouts: HashMap<BindGroupLayoutKey, wgpu::BindGroupLayout>,
    pipelines: HashMap<ComputePipelineCacheKey, wgpu::ComputePipeline>,
    shader_sources: HashMap<String, String>,
    frames: HashMap<u64, FrameResources>,
    next_slot_id: u64,
    active_slot_id: Option<u64>,
    max_in_flight: usize,
    texture_pool: HashMap<TextureDesc, Vec<wgpu::Texture>>,
    parameter_pool: HashMap<usize, Vec<wgpu::Buffer>>,
    history_bindings: HashMap<TextureId, GpuHistory>,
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
            shader_sources: HashMap::new(),
            frames: HashMap::new(),
            next_slot_id: 0,
            active_slot_id: None,
            max_in_flight: 3,
            texture_pool: HashMap::new(),
            parameter_pool: HashMap::new(),
            history_bindings: HashMap::new(),
        })
    }

    /// Returns the selected adapter.
    pub fn adapter(&self) -> &wgpu::Adapter {
        self.context.adapter()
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
        let resources = self
            .frames
            .get(&slot_id)
            .ok_or(WgpuBackendError::NoActiveFrame)?;
        let source = resources
            .textures
            .get(&texture)
            .ok_or(WgpuBackendError::UnknownTexture { texture })?;
        let desc = resources
            .texture_descs
            .get(&texture)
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
        let queue = self.context.queue();
        let padded_bytes_per_row = bytes_per_row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("motionforge.plan.readback"),
            size: padded_bytes_per_row as u64 * height as u64 * depth as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("motionforge.plan.readback.encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: source,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: depth,
            },
        );
        queue.submit([encoder.finish()]);
        resources.readback_leases.fetch_add(1, Ordering::AcqRel);
        let slice = readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        Ok(ReadbackTicket {
            buffer: readback,
            receiver,
            width,
            height,
            depth,
            padded_bytes_per_row,
            bytes_per_texel,
            readback_leases: Arc::clone(&resources.readback_leases),
            lease_released: false,
        })
    }

    /// Polls a readback without blocking and returns pixels only when mapping completed.
    pub fn poll_readback(
        &self,
        ticket: &mut ReadbackTicket,
    ) -> Result<Option<Vec<u8>>, WgpuBackendError> {
        self.context
            .device()
            .poll(wgpu::PollType::Poll)
            .map_err(|error| WgpuBackendError::Poll(error.to_string()))?;
        match ticket.receiver.try_recv() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => return Err(WgpuBackendError::Map(error.to_string())),
            Err(std::sync::mpsc::TryRecvError::Empty) => return Ok(None),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                return Err(WgpuBackendError::Map("readback callback was lost".into()));
            }
        }

        let slice = ticket.buffer.slice(..);
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| WgpuBackendError::Map(error.to_string()))?
            .to_vec();
        let width = ticket.width;
        let height = ticket.height;
        let depth = ticket.depth;
        let padded_bytes_per_row = ticket.padded_bytes_per_row;
        let layer_stride = padded_bytes_per_row as usize * height as usize;
        let row_stride = width as usize * ticket.bytes_per_texel;
        let mut output =
            vec![0_u8; width as usize * height as usize * depth as usize * ticket.bytes_per_texel];
        for layer in 0..depth as usize {
            for row in 0..height as usize {
                let source_start = layer * layer_stride + row * padded_bytes_per_row as usize;
                let target_start = layer * height as usize * row_stride + row * row_stride;
                output[target_start..target_start + row_stride]
                    .copy_from_slice(&mapped[source_start..source_start + row_stride]);
            }
        }
        drop(mapped);
        ticket.buffer.unmap();
        if !ticket.lease_released {
            ticket.readback_leases.fetch_sub(1, Ordering::AcqRel);
            ticket.lease_released = true;
        }
        Ok(Some(output))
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
        let source = match output_format {
            PixelFormat::Rgba8 | PixelFormat::Rgba16 => source.to_owned(),
            PixelFormat::Rgba16Float => source.replace("rgba8unorm", "rgba16float"),
            PixelFormat::Rgba32Float => source.replace("rgba8unorm", "rgba32float"),
        };
        let mut source_hasher = std::collections::hash_map::DefaultHasher::new();
        source.hash(&mut source_hasher);
        let pipeline_key = ComputePipelineCacheKey {
            shader: shader.clone(),
            dimension,
            input_format,
            output_format,
            extra_dimensions: extra_dimensions.to_vec(),
            source_hash: source_hasher.finish(),
        };
        if !self.pipelines.contains_key(&pipeline_key) {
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
        let Some(FrameResources {
            textures,
            texture_descs,
            persistent_textures,
            parameter_buffers,
            ..
        }) = self.frames.remove(&slot_id)
        else {
            return;
        };
        for (id, texture) in textures {
            if !persistent_textures.contains(&id)
                && let Some(desc) = texture_descs.get(&id)
            {
                self.texture_pool.entry(*desc).or_default().push(texture);
            }
        }
        for (size, buffer) in parameter_buffers {
            self.parameter_pool.entry(size).or_default().push(buffer);
        }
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
        self.frames.insert(
            slot_id,
            FrameResources {
                textures: HashMap::new(),
                texture_descs: HashMap::new(),
                persistent_textures: std::collections::HashSet::new(),
                parameter_buffers: Vec::new(),
                readback_leases: Arc::new(AtomicUsize::new(0)),
                completed: false,
            },
        );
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
            resources.texture_descs.insert(resource.id, resource.desc);
            if persistent {
                resources.persistent_textures.insert(resource.id);
            }
        }

        for pass in plan.passes() {
            match pass {
                Pass::Upload { texture, data } => {
                    let target = self
                        .frames
                        .get(&slot_id)
                        .and_then(|resources| resources.textures.get(texture))
                        .ok_or(WgpuBackendError::UnknownTexture { texture: *texture })?;
                    let desc = plan
                        .textures()
                        .iter()
                        .find(|resource| resource.id == *texture)
                        .expect("validated plan resource")
                        .desc;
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
                    let input = self
                        .frames
                        .get(&slot_id)
                        .and_then(|resources| resources.textures.get(&compute.reads[0]))
                        .ok_or(WgpuBackendError::UnknownTexture {
                            texture: compute.reads[0],
                        })?;
                    let output = self
                        .frames
                        .get(&slot_id)
                        .and_then(|resources| resources.textures.get(&compute.writes[0]))
                        .ok_or(WgpuBackendError::UnknownTexture {
                            texture: compute.writes[0],
                        })?;
                    let input_view = input.create_view(&wgpu::TextureViewDescriptor::default());
                    let output_view = output.create_view(&wgpu::TextureViewDescriptor::default());
                    let input_desc = plan
                        .textures()
                        .iter()
                        .find(|resource| resource.id == compute.reads[0])
                        .expect("validated plan input")
                        .desc;
                    let output_desc = plan
                        .textures()
                        .iter()
                        .find(|resource| resource.id == compute.writes[0])
                        .expect("validated plan output")
                        .desc;
                    if input_desc.dimension != output_desc.dimension {
                        return Err(WgpuBackendError::UnsupportedPass {
                            label: compute.label.clone(),
                        });
                    }
                    let extra_descriptors = compute
                        .reads
                        .iter()
                        .skip(1)
                        .map(|texture| {
                            plan.textures()
                                .iter()
                                .find(|resource| resource.id == *texture)
                                .ok_or(WgpuBackendError::UnknownTexture { texture: *texture })
                        })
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
                                .and_then(|resources| resources.textures.get(texture))
                                .expect("validated extra texture")
                                .create_view(&wgpu::TextureViewDescriptor::default())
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

/// Errors returned by the plan-driven wgpu backend.
#[derive(Debug)]
pub enum WgpuBackendError {
    /// The wgpu context could not be created.
    Context(String),
    /// The input frame descriptor is invalid.
    InvalidFrame(motionforge_core::DescriptorError),
    /// The persistent history descriptor is invalid.
    InvalidHistoryDescriptor(motionforge_core::DescriptorError),
    /// A persistent history ring must contain at least one slot.
    InvalidHistoryCapacity,
    /// A graph resource is not available to the backend.
    UnknownTexture { texture: TextureId },
    /// A readback request does not match the declared texture extent.
    ReadbackExtent {
        /// Texture being copied.
        texture: TextureId,
        /// Declared texture extent.
        expected: motionforge_core::Extent,
        /// Requested copy extent.
        actual: motionforge_core::Extent,
    },
    /// A readback size overflowed the host representation.
    ReadbackTooLarge { texture: TextureId },
    /// A frame slot or encoder is no longer available.
    NoActiveFrame,
    /// The backend reached its configured frame-slot limit.
    TooManyInFlightFrames { limit: usize },
    /// The backend was configured with an invalid frame-slot limit.
    InvalidMaxInFlight,
    /// A graph pass requires an operation not supported by this initial backend slice.
    UnsupportedPass { label: String },
    /// A graph texture is outside the supported format or dimension slice.
    UnsupportedTexture {
        /// Requested texture dimensionality.
        dimension: ResourceDimension,
        /// Requested texture format.
        format: PixelFormat,
    },
    /// No shader source is registered for a logical shader ID.
    UnknownShader(String),
    /// Readback mapping failed.
    Map(String),
    /// Device polling failed.
    Poll(String),
    /// The runtime completion callback disappeared before reporting completion.
    SubmissionLost,
    /// A history copy was requested before any frame had been written.
    HistoryEmpty,
    /// A graph references a history texture without a backend binding.
    UnboundHistory { texture: TextureId },
    /// A history copy source and destination do not have matching descriptors.
    HistoryDescriptorMismatch {
        /// Descriptor requested when the history was allocated.
        expected: TextureDesc,
        /// Descriptor found on the frame resource.
        actual: TextureDesc,
    },
}

impl fmt::Display for WgpuBackendError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Context(error) => write!(formatter, "GPU context failed: {error}"),
            Self::InvalidFrame(error) => write!(formatter, "invalid frame: {error}"),
            Self::InvalidHistoryDescriptor(error) => {
                write!(formatter, "invalid temporal history descriptor: {error}")
            }
            Self::InvalidHistoryCapacity => {
                formatter.write_str("temporal history capacity must be positive")
            }
            Self::UnknownTexture { texture } => write!(formatter, "unknown texture {texture:?}"),
            Self::ReadbackExtent {
                texture,
                expected,
                actual,
            } => write!(
                formatter,
                "readback for texture {texture:?} requested {actual:?}, expected {expected:?}"
            ),
            Self::ReadbackTooLarge { texture } => {
                write!(formatter, "readback for texture {texture:?} is too large")
            }
            Self::NoActiveFrame => formatter.write_str("no active frame resources are available"),
            Self::TooManyInFlightFrames { limit } => {
                write!(formatter, "maximum in-flight frame count reached ({limit})")
            }
            Self::InvalidMaxInFlight => {
                formatter.write_str("maximum in-flight frame count must be positive")
            }
            Self::UnsupportedPass { label } => write!(formatter, "unsupported pass: {label}"),
            Self::UnsupportedTexture { dimension, format } => {
                write!(formatter, "unsupported texture {dimension:?} {format:?}")
            }
            Self::UnknownShader(shader) => write!(formatter, "unknown shader: {shader}"),
            Self::Map(error) => write!(formatter, "readback mapping failed: {error}"),
            Self::Poll(error) => write!(formatter, "device polling failed: {error}"),
            Self::SubmissionLost => formatter.write_str("GPU submission completion was lost"),
            Self::HistoryEmpty => formatter.write_str("temporal history has no written frame"),
            Self::UnboundHistory { texture } => {
                write!(
                    formatter,
                    "history texture {texture:?} has no backend binding"
                )
            }
            Self::HistoryDescriptorMismatch { expected, actual } => write!(
                formatter,
                "temporal history descriptor {expected:?} does not match frame descriptor {actual:?}"
            ),
        }
    }
}

impl Error for WgpuBackendError {}

#[cfg(test)]
mod tests {
    use super::*;
    use motionforge_algorithms::{
        AffineWarp, BLEND_WGSL, BRIGHTNESS_CONTRAST_WGSL, BilinearTranslationWarp, Blend,
        BlendMode, COLOR_GRADE_LUT_WGSL, COLOR_GRADE_WGSL, ColorGrade, Complex32, DenseOpticalFlow,
        EXPOSURE_WGSL, Fft2d, GAMMA_WGSL, GaussianBlur, HUE_ROTATE_WGSL, LENS_FLARE_MULTI_WGSL,
        LENS_FLARE_WGSL, LEVELS_WGSL, LIFT_GAMMA_GAIN_WGSL, LUMINANCE_SOURCE_REDUCTION_WGSL,
        LUMINANCE_SOURCE_WGSL, LUT3D_WGSL, Lut3d, PhaseCorrelation, ProjectiveWarp,
        SATURATION_WGSL, TranslationWarp, VIBRANCE_WGSL, WHITE_BALANCE_WGSL, blend_rgba8,
        blur_rgba8, dense_optical_flow_rgba8, fft_2d, translation_from_correlation_surface,
        warp_rgba8_affine, warp_rgba8_bilinear_translation, warp_rgba8_projective,
        warp_rgba8_translation,
    };
    use motionforge_core::{
        AlphaMode, ColorMetadata, ColorSpace, DiscontinuityPolicy, TextureUsage, Timestamp,
    };
    use motionforge_gpu::{ComputePass, Executor, RenderGraph, ShaderId};

    #[test]
    fn required_gpu_policy_fails_when_an_adapter_is_unavailable() {
        if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_none() {
            return;
        }
        WgpuBackend::new()
            .expect("MOTIONFORGE_REQUIRE_GPU is set, but no usable wgpu adapter is available");
    }

    #[test]
    fn advertises_the_formats_used_by_the_wgpu_executor() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping wgpu capability validation: {error}");
                return;
            }
        };
        let capabilities = backend.capabilities();
        assert!(capabilities.supports_dimension(ResourceDimension::D3));
        assert!(capabilities.supports_format(PixelFormat::Rgba32Float));
        assert_eq!(capabilities.max_additional_sampled_resources, 4);
        assert!(!capabilities.supports_native_shaders);
    }

    #[test]
    fn allocates_bounded_persistent_gpu_history_and_resets_generation() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping temporal history GPU validation: {error}");
                return;
            }
        };
        let descriptor = TextureDesc::rgba8_2d(8, 8, TextureUsage::SAMPLED);
        assert!(matches!(
            backend.create_history(descriptor, 0),
            Err(WgpuBackendError::InvalidHistoryCapacity)
        ));
        let mut history = backend.create_history(descriptor, 3).unwrap();
        assert_eq!(history.capacity(), 3);
        assert_eq!(history.descriptor(), descriptor);
        assert_eq!(history.generation(), 0);
        assert!(!history.is_initialized());
        history.reset();
        assert_eq!(history.generation(), 1);
        assert_eq!(history.latest_slot(), None);
    }

    #[test]
    fn temporal_gpu_session_applies_first_frame_and_reset_policy() {
        let mut backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping temporal session validation: {error}");
                return;
            }
        };
        let descriptor = TextureDesc::rgba8_2d(8, 8, TextureUsage::SAMPLED);
        let requirements = TemporalRequirements::new(1, 0, 0, DiscontinuityPolicy::ResetHistory);
        let mut session =
            GpuTemporalSession::new(&backend, descriptor, 2, Some(1.0), 0.001, requirements)
                .unwrap();
        let frame = |index, timestamp| FrameDesc {
            image: descriptor,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(timestamp),
            index,
        };
        let mut graph = RenderGraph::new();
        let history_id = graph.import_history_texture(descriptor).unwrap();
        assert_eq!(
            session
                .prepare(&mut backend, history_id, frame(0, 0.0))
                .unwrap(),
            (TemporalFrameAction::Start, false)
        );
        assert_eq!(session.generation(), 0);
        assert_eq!(
            session
                .prepare(&mut backend, history_id, frame(2, 2.0))
                .unwrap(),
            (TemporalFrameAction::ResetHistory, false)
        );
        assert_eq!(session.generation(), 1);
    }

    #[test]
    fn copies_active_frame_texture_into_persistent_history() {
        let mut backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping temporal history copy validation: {error}");
                return;
            }
        };
        let descriptor =
            TextureDesc::rgba8_2d(4, 4, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(descriptor).unwrap();
        graph.add_upload(input, vec![37; 4 * 4 * 4]).unwrap();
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
        let mut encoder = backend.begin_frame(&frame).unwrap();
        backend.execute_plan(&plan, &mut encoder).unwrap();
        let mut history = backend.create_history(descriptor, 2).unwrap();
        assert_eq!(
            backend
                .copy_texture_to_history(&mut encoder, input, &mut history)
                .unwrap(),
            0
        );
        assert_eq!(history.latest_slot(), Some(0));
        let mut submission = backend.submit(encoder).unwrap();
        while backend.poll_submission(&mut submission).unwrap() == SubmissionStatus::Pending {
            std::thread::yield_now();
        }
    }

    #[test]
    fn binds_latest_history_texture_as_a_graph_sampled_input() {
        let mut backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping temporal history binding validation: {error}");
                return;
            }
        };
        let width = 8_u32;
        let height = 8_u32;
        let descriptor = TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        );
        let input_data = [42_u8, 84, 126, 255].repeat((width * height) as usize);
        let frame = FrameDesc {
            image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };

        let mut source_graph = RenderGraph::new();
        let source = source_graph.import_texture(descriptor).unwrap();
        source_graph.add_upload(source, input_data.clone()).unwrap();
        let source_plan = source_graph.finish().unwrap();
        let mut encoder = backend.begin_frame(&frame).unwrap();
        backend.execute_plan(&source_plan, &mut encoder).unwrap();
        let mut history = backend.create_history(descriptor, 2).unwrap();
        backend
            .copy_texture_to_history(&mut encoder, source, &mut history)
            .unwrap();
        let mut submission = backend.submit(encoder).unwrap();
        while backend.poll_submission(&mut submission).unwrap() == SubmissionStatus::Pending {
            std::thread::yield_now();
        }

        let source = history.descriptor();
        let mut graph = RenderGraph::new();
        let history_texture = graph.import_history_texture(source).unwrap();
        let output = graph
            .create_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ))
            .unwrap();
        let shader = motionforge_gpu::ShaderId::new("motionforge.test.history-copy");
        graph
            .register_wgsl(
                shader.clone(),
                r#"
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    textureStore(output_texture, vec2<i32>(id.xy), textureLoad(input_texture, vec2<i32>(id.xy), 0));
}
"#,
            )
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "history sampled copy".into(),
                shader,
                reads: vec![history_texture],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![],
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        backend.bind_history(history_texture, &history);
        let mut executor = Executor::new(backend);
        let mut submission = executor.execute(&frame, &plan).unwrap();
        let actual = executor
            .backend_mut()
            .readback_rgba8(output, width, height)
            .unwrap();
        assert_eq!(actual, input_data);
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            SubmissionStatus::Ready
        );
    }

    #[test]
    fn executes_a_graph_plan_and_reads_back_the_result() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping graph GPU validation: {error}");
                return;
            }
        };
        let width = 17;
        let height = 13;
        let input_data = (0..width * height * 4)
            .map(|index| ((index * 37) % 256) as u8)
            .collect::<Vec<_>>();
        let config = GaussianBlur::new(2, 1.0).unwrap();
        let expected = blur_rgba8(&input_data, width, height, config).unwrap();

        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(input, input_data).unwrap();
        let output = config.add_to_graph(&mut graph, input).unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };

        let mut executor = Executor::new(backend);
        let mut submission = executor.execute(&frame, &plan).unwrap();
        let mut readback = executor
            .backend_mut()
            .begin_readback_rgba8(output, width, height)
            .unwrap();
        let actual = loop {
            if let Some(output) = executor.backend_mut().poll_readback(&mut readback).unwrap() {
                break output;
            }
            std::thread::yield_now();
        };
        executor.backend_mut().recycle_textures();
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            motionforge_gpu::SubmissionStatus::Ready
        );
        assert_eq!(executor.backend().texture_count(), 0);
        assert_eq!(executor.backend().pooled_texture_count(), 3);

        for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (*actual as i16 - *expected as i16).abs() <= 2,
                "pixel byte {index} differs: GPU={actual}, CPU={expected}"
            );
        }
    }

    #[test]
    fn keeps_multiple_frame_slots_in_flight() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping frame-slot GPU validation: {error}");
                return;
            }
        };
        let width = 8_u32;
        let height = 8_u32;
        let input_data = [64_u8, 96, 128, 255].repeat((width * height) as usize);
        let config = GaussianBlur::new(1, 1.0).unwrap();
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(input, input_data).unwrap();
        let output = config.add_to_graph(&mut graph, input).unwrap();
        let plan = graph.finish().unwrap();
        let frame = |index| FrameDesc {
            image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(index as f64),
            index,
        };

        let mut executor = Executor::new(backend);
        let mut first = executor.execute(&frame(0), &plan).unwrap();
        let mut second = executor.execute(&frame(1), &plan).unwrap();
        assert_eq!(executor.backend().texture_count(), 6);
        let mut first_readback = executor
            .backend_mut()
            .begin_readback_for_submission(&first, output, width, height)
            .unwrap();
        assert!(matches!(
            executor
                .backend_mut()
                .begin_readback_for_submission(&first, output, width + 1, height),
            Err(WgpuBackendError::ReadbackExtent { .. })
        ));
        let mut second_readback = executor
            .backend_mut()
            .begin_readback_for_submission(&second, output, width, height)
            .unwrap();
        let mut first_output = None;
        let mut second_output = None;
        while first_output.is_none() || second_output.is_none() {
            if first_output.is_none() {
                first_output = executor
                    .backend_mut()
                    .poll_readback(&mut first_readback)
                    .unwrap();
            }
            if second_output.is_none() {
                second_output = executor
                    .backend_mut()
                    .poll_readback(&mut second_readback)
                    .unwrap();
            }
            if first_output.is_none() || second_output.is_none() {
                std::thread::yield_now();
            }
        }
        assert_eq!(first_output, second_output);
        assert_eq!(
            executor.poll_submission(&mut first).unwrap(),
            SubmissionStatus::Ready
        );
        assert_eq!(
            executor.poll_submission(&mut second).unwrap(),
            SubmissionStatus::Ready
        );
        assert_eq!(executor.backend().texture_count(), 0);
    }

    #[test]
    fn enforces_the_configured_in_flight_limit() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend.with_max_in_flight(1).unwrap(),
            Err(error) => {
                eprintln!("skipping frame-limit GPU validation: {error}");
                return;
            }
        };
        let frame = FrameDesc {
            image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        let mut executor = Executor::new(backend);
        let first = executor.backend_mut().begin_frame(&frame).unwrap();
        assert!(matches!(
            executor.backend_mut().begin_frame(&frame),
            Err(WgpuBackendError::TooManyInFlightFrames { limit: 1 })
        ));
        executor.backend_mut().abort(first);
    }

    #[test]
    fn executes_shader_source_embedded_in_a_graph_plan() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping custom shader GPU validation: {error}");
                return;
            }
        };
        let width = 8_u32;
        let height = 8_u32;
        let input_data = [42_u8, 84, 126, 255].repeat((width * height) as usize);
        let source = r#"
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> parameters: vec4<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= 8u || id.y >= 8u) { return; }
    textureStore(output_texture, vec2<i32>(id.xy), textureLoad(input_texture, vec2<i32>(id.xy), 0));
}
"#;

        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(input, input_data.clone()).unwrap();
        let output = graph
            .create_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ))
            .unwrap();
        let shader = motionforge_gpu::ShaderId::new("motionforge.test.copy");
        graph.register_wgsl(shader.clone(), source).unwrap();
        graph
            .add_compute_pass(motionforge_gpu::ComputePass {
                label: "custom shader copy".into(),
                shader,
                reads: vec![input],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![0; 16],
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };

        let mut executor = Executor::new(backend);
        let mut submission = executor.execute(&frame, &plan).unwrap();
        let mut readback = executor
            .backend_mut()
            .begin_readback_rgba8(output, width, height)
            .unwrap();
        let actual = loop {
            if let Some(output) = executor.backend_mut().poll_readback(&mut readback).unwrap() {
                break output;
            }
            std::thread::yield_now();
        };
        assert_eq!(actual, input_data);
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            motionforge_gpu::SubmissionStatus::Ready
        );
    }

    #[test]
    fn executes_fused_exposure_gamma_and_matches_unfused_plan() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping fused shader GPU validation: {error}");
                return;
            }
        };
        let width = 8_u32;
        let height = 8_u32;
        let input_data = [64_u8, 128, 192, 255].repeat((width * height) as usize);
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(input, input_data).unwrap();
        let middle = graph
            .create_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ))
            .unwrap();
        let output = graph
            .create_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ))
            .unwrap();
        let exposure = ShaderId::new("motionforge.exposure");
        let gamma = ShaderId::new("motionforge.gamma");
        graph
            .register_wgsl(exposure.clone(), EXPOSURE_WGSL)
            .unwrap();
        graph.register_wgsl(gamma.clone(), GAMMA_WGSL).unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "exposure".into(),
                shader: exposure,
                reads: vec![input],
                writes: vec![middle],
                workgroups: [1, 1, 1],
                parameters: [1.0_f32, 0.0, 0.0, 0.0]
                    .into_iter()
                    .flat_map(f32::to_ne_bytes)
                    .collect(),
            })
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "gamma".into(),
                shader: gamma,
                reads: vec![middle],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: [2.0_f32, 0.0, 0.0, 0.0]
                    .into_iter()
                    .flat_map(f32::to_ne_bytes)
                    .collect(),
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        let mut unfused = Executor::new(backend);
        let mut first = unfused.execute(&frame, &plan).unwrap();
        let expected = unfused
            .backend_mut()
            .readback_rgba8(output, width, height)
            .unwrap();
        let _ = unfused.poll_submission(&mut first);
        let mut fused = Executor::new(WgpuBackend::new().unwrap());
        let (mut second, report) = fused.execute_optimized(&frame, &plan).unwrap();
        let actual = fused
            .backend_mut()
            .readback_rgba8(output, width, height)
            .unwrap();
        let _ = fused.poll_submission(&mut second);
        assert_eq!(report.fused_passes, 1);
        assert_eq!(actual, expected);
    }

    #[test]
    fn gpu_fft_matches_the_cpu_reference() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping GPU FFT validation: {error}");
                return;
            }
        };
        let width = 4_u32;
        let height = 4_u32;
        let input = (0..(width * height) as usize)
            .map(|index| Complex32::new(index as f32 * 0.25, (index % 3) as f32 - 1.0))
            .collect::<Vec<_>>();
        let mut input_data = Vec::with_capacity(input.len() * 16);
        for value in &input {
            input_data.extend(value.re.to_ne_bytes());
            input_data.extend(value.im.to_ne_bytes());
            input_data.extend(0.0_f32.to_ne_bytes());
            input_data.extend(1.0_f32.to_ne_bytes());
        }
        let mut graph = RenderGraph::new();
        let input_texture = graph
            .import_texture(TextureDesc::rgba32_float_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(input_texture, input_data).unwrap();
        let output = Fft2d::forward(width, height)
            .unwrap()
            .add_to_graph(&mut graph, input_texture)
            .unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: TextureDesc::rgba32_float_2d(width, height, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Linear,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };

        let expected = fft_2d(&input, width, height).unwrap();
        let mut executor = Executor::new(backend);
        let mut submission = executor.execute(&frame, &plan).unwrap();
        let mut readback = executor
            .backend_mut()
            .begin_readback(output, width, height)
            .unwrap();
        let actual = loop {
            if let Some(bytes) = executor.backend_mut().poll_readback(&mut readback).unwrap() {
                break bytes;
            }
            std::thread::yield_now();
        };
        for (index, expected_value) in expected.iter().enumerate() {
            let base = index * 16;
            let actual_re = f32::from_ne_bytes(actual[base..base + 4].try_into().unwrap());
            let actual_im = f32::from_ne_bytes(actual[base + 4..base + 8].try_into().unwrap());
            assert!(
                (actual_re - expected_value.re).abs() < 0.001,
                "real at {index}"
            );
            assert!(
                (actual_im - expected_value.im).abs() < 0.001,
                "imaginary at {index}"
            );
        }
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            motionforge_gpu::SubmissionStatus::Ready
        );
    }

    #[test]
    fn gpu_phase_correlation_finds_translation() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping GPU phase-correlation validation: {error}");
                return;
            }
        };
        let width = 8_u32;
        let height = 8_u32;
        let mut reference = vec![0_u8; (width * height * 4) as usize];
        for y in 0..height {
            for x in 0..width {
                let value = ((x * 31 + y * 17) % 251) as u8;
                let offset = ((y * width + x) * 4) as usize;
                reference[offset..offset + 4].copy_from_slice(&[
                    value,
                    value / 2,
                    255 - value,
                    255,
                ]);
            }
        }
        let mut current = vec![0_u8; reference.len()];
        for y in 0..height {
            for x in 0..width {
                let source_x = (x + width - 1) % width;
                let source = ((y * width + source_x) * 4) as usize;
                let destination = ((y * width + x) * 4) as usize;
                current[destination..destination + 4]
                    .copy_from_slice(&reference[source..source + 4]);
            }
        }
        let mut graph = RenderGraph::new();
        let descriptor = TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        );
        let reference_texture = graph.import_texture(descriptor).unwrap();
        let current_texture = graph.import_texture(descriptor).unwrap();
        graph.add_upload(reference_texture, reference).unwrap();
        graph.add_upload(current_texture, current).unwrap();
        let output = PhaseCorrelation::new(width, height)
            .unwrap()
            .add_to_graph(&mut graph, reference_texture, current_texture)
            .unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: descriptor,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };

        let mut executor = Executor::new(backend);
        let mut submission = executor.execute(&frame, &plan).unwrap();
        let mut readback = executor
            .backend_mut()
            .begin_readback(output, width, height)
            .unwrap();
        let actual = loop {
            if let Some(bytes) = executor.backend_mut().poll_readback(&mut readback).unwrap() {
                break bytes;
            }
            std::thread::yield_now();
        };
        let estimate = translation_from_correlation_surface(&actual, width, height).unwrap();
        assert_eq!(
            estimate.vector(),
            motionforge_algorithms::MotionVector { dx: 1, dy: 0 }
        );
        assert!(estimate.confidence() > 0.9);
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            motionforge_gpu::SubmissionStatus::Ready
        );
    }

    #[test]
    fn gpu_dense_optical_flow_matches_cpu_at_a_representative_pixel() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping GPU dense-flow validation: {error}");
                return;
            }
        };
        let width = 32_u32;
        let height = 24_u32;
        let mut reference = vec![0_u8; (width * height * 4) as usize];
        for y in 0..height {
            for x in 0..width {
                let value = ((x * 19 + y * 37 + (x * y) % 29) % 251) as u8;
                let offset = ((y * width + x) * 4) as usize;
                reference[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
            }
        }
        let mut current = vec![0_u8; reference.len()];
        for y in 0..height {
            for x in 0..width {
                let source_x = (x + width - 1) % width;
                let source = ((y * width + source_x) * 4) as usize;
                let destination = ((y * width + x) * 4) as usize;
                current[destination..destination + 4]
                    .copy_from_slice(&reference[source..source + 4]);
            }
        }
        let expected = dense_optical_flow_rgba8(&reference, &current, width, height, 3).unwrap();
        let mut graph = RenderGraph::new();
        let descriptor = TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        );
        let reference_texture = graph.import_texture(descriptor).unwrap();
        let current_texture = graph.import_texture(descriptor).unwrap();
        graph.add_upload(reference_texture, reference).unwrap();
        graph.add_upload(current_texture, current).unwrap();
        let output = DenseOpticalFlow::new(width, height, 3)
            .unwrap()
            .add_to_graph(&mut graph, reference_texture, current_texture)
            .unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: descriptor,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        let mut executor = Executor::new(backend);
        let mut submission = executor.execute(&frame, &plan).unwrap();
        let mut readback = executor
            .backend_mut()
            .begin_readback(output, width, height)
            .unwrap();
        let actual = loop {
            if let Some(bytes) = executor.backend_mut().poll_readback(&mut readback).unwrap() {
                break bytes;
            }
            std::thread::yield_now();
        };
        let center = expected.get(16, 12).unwrap();
        let base = ((12 * width + 16) * 16) as usize;
        let actual_dx = f32::from_ne_bytes(actual[base..base + 4].try_into().unwrap());
        let actual_dy = f32::from_ne_bytes(actual[base + 4..base + 8].try_into().unwrap());
        let actual_confidence = f32::from_ne_bytes(actual[base + 8..base + 12].try_into().unwrap());
        assert!((actual_dx - center.dx).abs() < 0.001);
        assert!((actual_dy - center.dy).abs() < 0.001);
        assert!((actual_confidence - center.confidence).abs() < 0.001);
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            motionforge_gpu::SubmissionStatus::Ready
        );
    }

    #[test]
    fn executes_all_photoshop_blend_modes_against_cpu_reference() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping blend mode GPU validation: {error}");
                return;
            }
        };
        let width = 7_u32;
        let height = 5_u32;
        let background = (0..width * height * 4)
            .map(|index| ((index * 31 + 17) % 256) as u8)
            .collect::<Vec<_>>();
        let foreground = (0..width * height * 4)
            .map(|index| ((index * 47 + 53) % 256) as u8)
            .collect::<Vec<_>>();
        let modes = [
            BlendMode::Normal,
            BlendMode::Dissolve,
            BlendMode::Behind,
            BlendMode::Clear,
            BlendMode::Add,
            BlendMode::Multiply,
            BlendMode::Screen,
            BlendMode::Darken,
            BlendMode::Lighten,
            BlendMode::ColorBurn,
            BlendMode::LinearBurn,
            BlendMode::DarkerColor,
            BlendMode::ColorDodge,
            BlendMode::LinearDodge,
            BlendMode::LighterColor,
            BlendMode::Overlay,
            BlendMode::SoftLight,
            BlendMode::HardLight,
            BlendMode::VividLight,
            BlendMode::LinearLight,
            BlendMode::PinLight,
            BlendMode::HardMix,
            BlendMode::Difference,
            BlendMode::Exclusion,
            BlendMode::Subtract,
            BlendMode::Divide,
            BlendMode::Hue,
            BlendMode::Saturation,
            BlendMode::Color,
            BlendMode::Luminosity,
            BlendMode::PassThrough,
        ];
        let frame = FrameDesc {
            image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Straight,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        let mut executor = Executor::new(backend);
        for (index, mode) in modes.into_iter().enumerate() {
            let mut graph = RenderGraph::new();
            let background_id = graph
                .import_texture(TextureDesc::rgba8_2d(
                    width,
                    height,
                    TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ))
                .unwrap();
            let foreground_id = graph
                .import_texture(TextureDesc::rgba8_2d(
                    width,
                    height,
                    TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ))
                .unwrap();
            graph.add_upload(background_id, background.clone()).unwrap();
            graph.add_upload(foreground_id, foreground.clone()).unwrap();
            let config = Blend::new(mode, 0.73).unwrap();
            let output = config
                .add_to_graph(&mut graph, background_id, foreground_id)
                .unwrap();
            let plan = graph.finish().unwrap();
            assert_eq!(
                plan.shader_source(&ShaderId::new("motionforge.blend")),
                Some(BLEND_WGSL)
            );
            let mut submission = executor
                .execute(
                    &FrameDesc {
                        index: index as u64,
                        timestamp: Timestamp(index as f64),
                        ..frame
                    },
                    &plan,
                )
                .unwrap();
            let actual = executor
                .backend_mut()
                .readback_rgba8(output, width, height)
                .unwrap();
            let expected = blend_rgba8(&background, &foreground, width, height, config).unwrap();
            for (byte, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (i16::from(*actual) - i16::from(*expected)).abs() <= 3,
                    "mode {mode:?} index {index} byte {byte}: GPU={actual} CPU={expected}"
                );
            }
            assert_eq!(
                executor.poll_submission(&mut submission).unwrap(),
                SubmissionStatus::Ready
            );
        }
    }

    #[test]
    fn executes_translation_warp_from_the_algorithm_graph_builder() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping translation warp GPU validation: {error}");
                return;
            }
        };
        let width = 19_u32;
        let height = 11_u32;
        let input_data = (0..width * height * 4)
            .map(|index| ((index * 29) % 256) as u8)
            .collect::<Vec<_>>();
        let warp = TranslationWarp::new(2, -1);
        let expected = warp_rgba8_translation(&input_data, width, height, warp).unwrap();

        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(input, input_data).unwrap();
        let output = warp.add_to_graph(&mut graph, input).unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };

        let mut executor = Executor::new(backend);
        let mut submission = executor.execute(&frame, &plan).unwrap();
        let mut readback = executor
            .backend_mut()
            .begin_readback_rgba8(output, width, height)
            .unwrap();
        let actual = loop {
            if let Some(output) = executor.backend_mut().poll_readback(&mut readback).unwrap() {
                break output;
            }
            std::thread::yield_now();
        };

        assert_eq!(actual, expected);
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            motionforge_gpu::SubmissionStatus::Ready
        );
    }

    #[test]
    fn executes_bilinear_translation_warp_from_the_algorithm_graph_builder() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping bilinear translation warp GPU validation: {error}");
                return;
            }
        };
        let width = 19_u32;
        let height = 11_u32;
        let input_data = (0..width * height * 4)
            .map(|index| ((index * 29) % 256) as u8)
            .collect::<Vec<_>>();
        let warp = BilinearTranslationWarp::new(0.375, -0.625);
        let expected = warp_rgba8_bilinear_translation(&input_data, width, height, warp).unwrap();

        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(input, input_data).unwrap();
        let output = warp.add_to_graph(&mut graph, input).unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };

        let mut executor = Executor::new(backend);
        let mut submission = executor.execute(&frame, &plan).unwrap();
        let actual = executor
            .backend_mut()
            .readback_rgba8(output, width, height)
            .unwrap();

        for (actual, expected) in actual.iter().zip(expected.iter()) {
            assert!((i16::from(*actual) - i16::from(*expected)).abs() <= 1);
        }
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            motionforge_gpu::SubmissionStatus::Ready
        );
    }

    #[test]
    fn executes_affine_warp_from_the_algorithm_graph_builder() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping affine warp GPU validation: {error}");
                return;
            }
        };
        let width = 19_u32;
        let height = 11_u32;
        let input_data = (0..width * height * 4)
            .map(|index| ((index * 29) % 256) as u8)
            .collect::<Vec<_>>();
        let warp = AffineWarp::new([1.0, 0.0, 0.375], [0.0, 1.0, -0.625]);
        let expected = warp_rgba8_affine(&input_data, width, height, warp).unwrap();

        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(input, input_data).unwrap();
        let output = warp.add_to_graph(&mut graph, input).unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };

        let mut executor = Executor::new(backend);
        let mut submission = executor.execute(&frame, &plan).unwrap();
        let actual = executor
            .backend_mut()
            .readback_rgba8(output, width, height)
            .unwrap();

        for (actual, expected) in actual.iter().zip(expected.iter()) {
            assert!((i16::from(*actual) - i16::from(*expected)).abs() <= 1);
        }
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            motionforge_gpu::SubmissionStatus::Ready
        );
    }

    #[test]
    fn executes_projective_warp_from_the_algorithm_graph_builder() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping projective warp GPU validation: {error}");
                return;
            }
        };
        let width = 19_u32;
        let height = 11_u32;
        let input_data = (0..width * height * 4)
            .map(|index| ((index * 31) % 256) as u8)
            .collect::<Vec<_>>();
        let warp =
            ProjectiveWarp::new([1.0, 0.0, 0.375, 0.0, 1.0, -0.625, 0.001, 0.0005, 1.0]).unwrap();
        let expected = warp_rgba8_projective(&input_data, width, height, warp).unwrap();

        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(input, input_data).unwrap();
        let output = warp.add_to_graph(&mut graph, input).unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };

        let mut executor = Executor::new(backend);
        let mut submission = executor.execute(&frame, &plan).unwrap();
        let actual = executor
            .backend_mut()
            .readback_rgba8(output, width, height)
            .unwrap();

        for (actual, expected) in actual.iter().zip(expected.iter()) {
            assert!((i16::from(*actual) - i16::from(*expected)).abs() <= 1);
        }
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            motionforge_gpu::SubmissionStatus::Ready
        );
    }

    #[test]
    fn executes_float16_and_float32_custom_formats() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping wide-format GPU validation: {error}");
                return;
            }
        };
        let source = r#"
@group(0) @binding(0) var input_texture: texture_2d<INPUT>;
@group(0) @binding(1) var output_texture: texture_storage_2d<FORMAT, write>;
@group(0) @binding(2) var<uniform> parameters: vec4<u32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    textureStore(output_texture, vec2<i32>(id.xy), textureLoad(input_texture, vec2<i32>(id.xy), 0));
}
"#;
        let width = 2_u32;
        let height = 2_u32;
        let mut executor = Executor::new(backend);

        for (format, storage_format, input_kind, input_data) in [
            (
                PixelFormat::Rgba16Float,
                "rgba16float",
                "f32",
                vec![0_u8; 2 * 2 * 8],
            ),
            (
                PixelFormat::Rgba32Float,
                "rgba32float",
                "f32",
                vec![0_u8; 2 * 2 * 16],
            ),
            (
                PixelFormat::Rgba16,
                "rgba16uint",
                "u32",
                vec![0_u8; 2 * 2 * 8],
            ),
        ] {
            let descriptor = TextureDesc {
                dimension: ResourceDimension::D2,
                extent: motionforge_core::Extent::new_2d(width, height),
                format,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                mip_levels: 1,
                array_layers: 1,
            };
            let mut graph = RenderGraph::new();
            let input = graph.import_texture(descriptor).unwrap();
            graph.add_upload(input, input_data.clone()).unwrap();
            let output = graph
                .import_texture(TextureDesc {
                    usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
                    ..descriptor
                })
                .unwrap();
            let shader = ShaderId::new(format!("wide-format-{storage_format}"));
            graph
                .register_wgsl(
                    shader.clone(),
                    source
                        .replace("FORMAT", storage_format)
                        .replace("INPUT", input_kind),
                )
                .unwrap();
            graph
                .add_compute_pass(ComputePass {
                    label: format!("copy {storage_format}"),
                    shader,
                    reads: vec![input],
                    writes: vec![output],
                    workgroups: [width, height, 1],
                    parameters: vec![0; 16],
                })
                .unwrap();
            let plan = graph.finish().unwrap();
            let frame = FrameDesc {
                image: descriptor,
                color: ColorMetadata {
                    color_space: ColorSpace::Linear,
                    alpha_mode: AlphaMode::Straight,
                },
                timestamp: Timestamp(0.0),
                index: 0,
            };
            let submission = executor.execute(&frame, &plan).unwrap();
            let mut ticket = executor
                .backend_mut()
                .begin_readback_for_submission(&submission, output, width, height)
                .unwrap();
            let actual = loop {
                if let Some(output) = executor.backend_mut().poll_readback(&mut ticket).unwrap() {
                    break output;
                }
                std::thread::yield_now();
            };
            assert_eq!(actual.len(), input_data.len());
        }
    }

    #[test]
    fn lens_flare_float_output_preserves_energy_above_one() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping HDR lens-flare validation: {error}");
                return;
            }
        };
        let mut parameters = Vec::with_capacity(33 * 16);
        let mut push = |values: [f32; 4]| {
            parameters.extend(values.into_iter().flat_map(f32::to_ne_bytes));
        };
        push([0.5, 0.5, 0.0, 1.0]);
        push([0.0, 0.0, 0.5, 0.0]);
        push([0.0, 0.0, 0.0, 4.0]);
        push([1.0, 1.0, 1.0, 1.0]);
        push([0.0; 4]);
        for _ in 1..8 {
            push([-1.0, 0.0, 0.0, 0.0]);
            push([0.0; 4]);
            push([0.0; 4]);
            push([0.0; 4]);
        }
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                1,
                1,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(input, vec![0, 0, 0, 255]).unwrap();
        let output = graph
            .create_texture(TextureDesc::rgba32_float_2d(
                1,
                1,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ))
            .unwrap();
        let shader = ShaderId::new("motionforge.lens_flare.hdr-test");
        graph
            .register_wgsl(shader.clone(), LENS_FLARE_WGSL)
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "lens flare HDR test".into(),
                shader,
                reads: vec![input],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters,
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        let mut executor = Executor::new(backend);
        let submission = executor.execute(&frame, &plan).unwrap();
        let mut ticket = executor
            .backend_mut()
            .begin_readback_for_submission(&submission, output, 1, 1)
            .unwrap();
        let bytes = loop {
            if let Some(bytes) = executor.backend_mut().poll_readback(&mut ticket).unwrap() {
                break bytes;
            }
            std::thread::yield_now();
        };
        let red = f32::from_ne_bytes(bytes[0..4].try_into().unwrap());
        assert!(red > 1.0, "HDR flare energy was clamped: {red}");
    }

    #[test]
    fn lens_flare_occlusion_reads_an_external_matte() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping lens-flare occlusion validation: {error}");
                return;
            }
        };
        let mut parameters = Vec::with_capacity(34 * 16);
        let mut push = |values: [f32; 4]| {
            parameters.extend(values.into_iter().flat_map(f32::to_ne_bytes));
        };
        push([0.5, 0.5, 0.0, 0.0]);
        push([0.5, 1.0, 0.0, 0.0]);
        push([0.0, 0.0, 0.5, 0.0]);
        push([0.0, 0.0, 0.0, 1.0]);
        push([1.0, 1.0, 1.0, 1.0]);
        push([0.0; 4]);
        for _ in 1..8 {
            push([-1.0, 0.0, 0.0, 0.0]);
            push([0.0; 4]);
            push([0.0; 4]);
            push([0.0; 4]);
        }
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                1,
                1,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let matte = graph
            .import_texture(TextureDesc::rgba8_2d(
                1,
                1,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(input, vec![0, 0, 0, 255]).unwrap();
        graph.add_upload(matte, vec![255, 255, 255, 255]).unwrap();
        let output = graph
            .create_texture(TextureDesc::rgba8_2d(
                1,
                1,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ))
            .unwrap();
        let shader = ShaderId::new("motionforge.lens_flare.occluded");
        graph
            .register_wgsl(
                shader.clone(),
                motionforge_algorithms::LENS_FLARE_OCCLUDED_WGSL,
            )
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "lens flare occlusion test".into(),
                shader,
                reads: vec![input, matte],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters,
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        let mut executor = Executor::new(backend);
        let mut submission = executor.execute(&frame, &plan).unwrap();
        let output_pixels = executor.backend_mut().readback_rgba8(output, 1, 1).unwrap();
        assert_eq!(output_pixels, vec![0, 0, 0, 255]);
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            motionforge_gpu::SubmissionStatus::Ready
        );
    }

    #[test]
    fn gpu_luminance_source_extraction_matches_the_threshold_contract() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping luminance source extraction validation: {error}");
                return;
            }
        };
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                1,
                1,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(input, vec![255, 255, 255, 255]).unwrap();
        let output = graph
            .create_texture(TextureDesc::rgba32_float_2d(
                1,
                1,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ))
            .unwrap();
        let shader = ShaderId::new("motionforge.lens_flare.source_extraction");
        graph
            .register_wgsl(shader.clone(), LUMINANCE_SOURCE_WGSL)
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "luminance source extraction test".into(),
                shader,
                reads: vec![input],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: [0.5_f32, 0.1, 0.0, 0.0]
                    .into_iter()
                    .flat_map(f32::to_ne_bytes)
                    .collect(),
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        let mut executor = Executor::new(backend);
        let submission = executor.execute(&frame, &plan).unwrap();
        let mut ticket = executor
            .backend_mut()
            .begin_readback_for_submission(&submission, output, 1, 1)
            .unwrap();
        let bytes = loop {
            if let Some(bytes) = executor.backend_mut().poll_readback(&mut ticket).unwrap() {
                break bytes;
            }
            std::thread::yield_now();
        };
        let confidence = f32::from_ne_bytes(bytes[0..4].try_into().unwrap());
        let luminance = f32::from_ne_bytes(bytes[4..8].try_into().unwrap());
        assert!((confidence - 1.0).abs() < 0.001);
        assert!((luminance - 1.0).abs() < 0.001);
    }

    #[test]
    fn gpu_multi_source_flare_renders_in_one_dispatch() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping multi-source flare validation: {error}");
                return;
            }
        };
        let mut parameters = Vec::with_capacity(41 * 16);
        let mut push = |values: [f32; 4]| {
            parameters.extend(values.into_iter().flat_map(f32::to_ne_bytes));
        };
        push([2.0, 0.0, 0.0, 0.0]);
        push([0.5, 0.5, 0.0, 0.0]);
        push([0.5, 0.5, 0.0, 0.0]);
        for _ in 2..8 {
            push([0.0; 4]);
        }
        push([0.0, 0.0, 0.5, 0.0]);
        push([0.0, 0.0, 0.0, 1.0]);
        push([1.0, 1.0, 1.0, 1.0]);
        push([0.0; 4]);
        for _ in 1..8 {
            push([-1.0, 0.0, 0.0, 0.0]);
            push([0.0; 4]);
            push([0.0; 4]);
            push([0.0; 4]);
        }
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                1,
                1,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(input, vec![0, 0, 0, 255]).unwrap();
        let output = graph
            .create_texture(TextureDesc::rgba8_2d(
                1,
                1,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ))
            .unwrap();
        let shader = ShaderId::new("motionforge.lens_flare.multi");
        graph
            .register_wgsl(shader.clone(), LENS_FLARE_MULTI_WGSL)
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "multi-source flare test".into(),
                shader,
                reads: vec![input],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters,
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        let mut executor = Executor::new(backend);
        let mut submission = executor.execute(&frame, &plan).unwrap();
        let output_pixels = executor.backend_mut().readback_rgba8(output, 1, 1).unwrap();
        assert!(output_pixels[0] > 0);
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            motionforge_gpu::SubmissionStatus::Ready
        );
    }

    #[test]
    fn gpu_source_confidence_reduction_reads_one_visibility_value_per_source() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping source confidence reduction validation: {error}");
                return;
            }
        };
        let mut confidence_data = Vec::new();
        for confidence in [1.0_f32, 0.0] {
            confidence_data.extend([confidence, confidence, 0.0, 1.0]);
        }
        let mut parameters = Vec::with_capacity(9 * 16);
        let mut push = |values: [f32; 4]| {
            parameters.extend(values.into_iter().flat_map(f32::to_ne_bytes));
        };
        push([2.0, 0.5, 0.75, 0.0]);
        push([0.25, 0.5, 0.0, 0.0]);
        push([0.75, 0.5, 0.0, 0.0]);
        for _ in 2..8 {
            push([0.0; 4]);
        }

        let mut graph = RenderGraph::new();
        let confidence = graph
            .import_texture(TextureDesc::rgba32_float_2d(
                2,
                1,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph
            .add_upload(
                confidence,
                confidence_data
                    .into_iter()
                    .flat_map(f32::to_ne_bytes)
                    .collect(),
            )
            .unwrap();
        let output = graph
            .create_texture(TextureDesc::rgba8_2d(
                8,
                1,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ))
            .unwrap();
        let shader = ShaderId::new("motionforge.lens_flare.source_confidence_reduction");
        graph
            .register_wgsl(shader.clone(), LUMINANCE_SOURCE_REDUCTION_WGSL)
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "source confidence reduction test".into(),
                shader,
                reads: vec![confidence],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters,
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: TextureDesc::rgba8_2d(2, 1, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        let mut executor = Executor::new(backend);
        let _submission = executor.execute(&frame, &plan).unwrap();
        let output_pixels = executor.backend_mut().readback_rgba8(output, 8, 1).unwrap();
        assert!(output_pixels[0] > 250);
        assert!(output_pixels[4] < 5);
    }

    #[test]
    fn gpu_multi_source_flare_consumes_reduced_visibility_texture() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping multi-source confidence flare validation: {error}");
                return;
            }
        };
        let mut visibility_data = vec![0_u8; 8 * 4];
        visibility_data[0] = 255;
        visibility_data[3] = 255;
        let mut parameters = Vec::with_capacity(41 * 16);
        let mut push = |values: [f32; 4]| {
            parameters.extend(values.into_iter().flat_map(f32::to_ne_bytes));
        };
        push([1.0, 0.0, 0.0, 0.0]);
        push([0.5, 0.5, 0.0, 0.0]);
        for _ in 1..8 {
            push([0.0; 4]);
        }
        push([0.0, 0.0, 0.5, 0.0]);
        push([0.0, 0.0, 0.0, 1.0]);
        push([1.0, 1.0, 1.0, 1.0]);
        push([0.0; 4]);
        for _ in 1..8 {
            push([-1.0, 0.0, 0.0, 0.0]);
            push([0.0; 4]);
            push([0.0; 4]);
            push([0.0; 4]);
        }
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                1,
                1,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let visibility = graph
            .import_texture(TextureDesc::rgba8_2d(
                8,
                1,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(input, vec![0, 0, 0, 255]).unwrap();
        graph.add_upload(visibility, visibility_data).unwrap();
        let output = graph
            .create_texture(TextureDesc::rgba8_2d(
                1,
                1,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ))
            .unwrap();
        let shader = ShaderId::new("motionforge.lens_flare.multi.confidence");
        graph
            .register_wgsl(
                shader.clone(),
                motionforge_algorithms::LENS_FLARE_MULTI_CONFIDENCE_WGSL,
            )
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "multi-source confidence flare test".into(),
                shader,
                reads: vec![input, visibility],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters,
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        let mut executor = Executor::new(backend);
        let mut submission = executor.execute(&frame, &plan).unwrap();
        let output_pixels = executor.backend_mut().readback_rgba8(output, 1, 1).unwrap();
        assert!(output_pixels[0] > 0);
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            motionforge_gpu::SubmissionStatus::Ready
        );
    }

    #[test]
    fn color_effect_shaders_compile_and_execute_on_gpu() {
        let shaders = [
            ("motionforge.levels", LEVELS_WGSL, vec![0; 32]),
            ("motionforge.exposure", EXPOSURE_WGSL, vec![0; 16]),
            (
                "motionforge.brightness-contrast",
                BRIGHTNESS_CONTRAST_WGSL,
                vec![0; 16],
            ),
            ("motionforge.gamma", GAMMA_WGSL, vec![0; 16]),
            ("motionforge.white-balance", WHITE_BALANCE_WGSL, vec![0; 16]),
            (
                "motionforge.lift-gamma-gain",
                LIFT_GAMMA_GAIN_WGSL,
                vec![0; 48],
            ),
            ("motionforge.saturation", SATURATION_WGSL, vec![0; 16]),
            ("motionforge.vibrance", VIBRANCE_WGSL, vec![0; 16]),
            ("motionforge.hue-rotate", HUE_ROTATE_WGSL, vec![0; 16]),
            ("motionforge.color-grade", COLOR_GRADE_WGSL, vec![0; 128]),
        ];
        for (shader_name, source, parameters) in shaders {
            let backend = match WgpuBackend::new() {
                Ok(backend) => backend,
                Err(error) => {
                    eprintln!("skipping color shader GPU validation: {error}");
                    return;
                }
            };
            let width = 4;
            let height = 4;
            let input_data = [64_u8, 128, 192, 255].repeat(width * height);
            let mut graph = RenderGraph::new();
            let input = graph
                .import_texture(TextureDesc::rgba8_2d(
                    width as u32,
                    height as u32,
                    TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ))
                .unwrap();
            graph.add_upload(input, input_data).unwrap();
            let output = graph
                .create_texture(TextureDesc::rgba8_2d(
                    width as u32,
                    height as u32,
                    TextureUsage::SAMPLED | TextureUsage::STORAGE,
                ))
                .unwrap();
            let shader = ShaderId::new(shader_name);
            graph.register_wgsl(shader.clone(), source).unwrap();
            graph
                .add_compute_pass(ComputePass {
                    label: shader_name.into(),
                    shader,
                    reads: vec![input],
                    writes: vec![output],
                    workgroups: [1, 1, 1],
                    parameters,
                })
                .unwrap();
            let plan = graph.finish().unwrap();
            let frame = FrameDesc {
                image: TextureDesc::rgba8_2d(width as u32, height as u32, TextureUsage::SAMPLED),
                color: ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Opaque,
                },
                timestamp: Timestamp(0.0),
                index: 0,
            };
            let mut executor = Executor::new(backend);
            let mut submission = executor.execute(&frame, &plan).unwrap();
            let mut readback = executor
                .backend_mut()
                .begin_readback_rgba8(output, width as u32, height as u32)
                .unwrap();
            let actual = loop {
                if let Some(output) = executor.backend_mut().poll_readback(&mut readback).unwrap() {
                    break output;
                }
                std::thread::yield_now();
            };
            assert_eq!(actual.len(), width * height * 4);
            assert_eq!(
                executor.poll_submission(&mut submission).unwrap(),
                motionforge_gpu::SubmissionStatus::Ready
            );
        }
    }

    #[test]
    fn executes_identity_3d_lut_on_a_2d_image() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping 3D LUT GPU validation: {error}");
                return;
            }
        };
        let width = 4_u32;
        let height = 2_u32;
        let input_data = [32_u8, 96, 224, 255, 220, 128, 40, 17].repeat(4);
        let lut = Lut3d::identity(2).unwrap();
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(input, input_data.clone()).unwrap();
        let lut_texture = graph
            .import_texture(TextureDesc::rgba8_3d(
                2,
                2,
                2,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph
            .add_upload(lut_texture, lut.rgba8_data().to_vec())
            .unwrap();
        let output = graph
            .create_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ))
            .unwrap();
        let shader = ShaderId::new("test.lut3d");
        graph.register_wgsl(shader.clone(), LUT3D_WGSL).unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "identity 3D LUT".into(),
                shader,
                reads: vec![input, lut_texture],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: lut.parameters(),
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        let mut executor = Executor::new(backend);
        let mut submission = executor.execute(&frame, &plan).unwrap();
        let actual = executor
            .backend_mut()
            .readback_rgba8(output, width, height)
            .unwrap();
        assert_eq!(actual, input_data);
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            motionforge_gpu::SubmissionStatus::Ready
        );
    }

    #[test]
    fn executes_fused_color_grade_with_identity_lut_on_gpu() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping fused color grade LUT validation: {error}");
                return;
            }
        };
        let width = 2_u32;
        let height = 1_u32;
        let input_data = vec![20_u8, 80, 160, 17, 200, 100, 40, 231];
        let lut = Lut3d::identity(2).unwrap();
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(input, input_data.clone()).unwrap();
        let lut_texture = graph
            .import_texture(TextureDesc::rgba8_3d(
                2,
                2,
                2,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph
            .add_upload(lut_texture, lut.rgba8_data().to_vec())
            .unwrap();
        let output = graph
            .create_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ))
            .unwrap();
        let shader = ShaderId::new("test.color-grade-lut");
        graph
            .register_wgsl(shader.clone(), COLOR_GRADE_LUT_WGSL)
            .unwrap();
        let mut parameters = ColorGrade::default().parameters();
        parameters[124..128].copy_from_slice(&2.0_f32.to_ne_bytes());
        parameters.extend(
            [0.0_f32, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]
                .into_iter()
                .flat_map(f32::to_ne_bytes),
        );
        graph
            .add_compute_pass(ComputePass {
                label: "identity color grade LUT".into(),
                shader,
                reads: vec![input, lut_texture],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters,
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        let mut executor = Executor::new(backend);
        let mut submission = executor.execute(&frame, &plan).unwrap();
        let actual = executor
            .backend_mut()
            .readback_rgba8(output, width, height)
            .unwrap();
        assert_eq!(actual, input_data);
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            motionforge_gpu::SubmissionStatus::Ready
        );
    }

    #[test]
    fn executes_and_reads_back_a_3d_texture() {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping 3D texture GPU validation: {error}");
                return;
            }
        };
        let width = 4_u32;
        let height = 3_u32;
        let depth = 2_u32;
        let input_data = (0..width * height * depth)
            .flat_map(|value| [value as u8, 64, 128, 255])
            .collect::<Vec<_>>();
        let shader_source = r#"
@group(0) @binding(0) var input_texture: texture_3d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: vec4<u32>;
@compute @workgroup_size(2, 2, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(input_texture);
    if (any(id >= size)) { return; }
    let pixel = textureLoad(input_texture, vec3<i32>(id), 0);
    textureStore(output_texture, vec3<i32>(id), vec4<f32>(1.0 - pixel.rgb, pixel.a));
}
"#;
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_3d(
                width,
                height,
                depth,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(input, input_data.clone()).unwrap();
        let output = graph
            .create_texture(TextureDesc::rgba8_3d(
                width,
                height,
                depth,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ))
            .unwrap();
        let shader = ShaderId::new("test.volume.invert");
        graph.register_wgsl(shader.clone(), shader_source).unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "3D invert".into(),
                shader,
                reads: vec![input],
                writes: vec![output],
                workgroups: [2, 2, 2],
                parameters: vec![0; 16],
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        let mut executor = Executor::new(backend);
        let mut submission = executor.execute(&frame, &plan).unwrap();
        let mut readback = executor
            .backend_mut()
            .begin_readback_rgba8_3d(output, width, height, depth)
            .unwrap();
        let actual = loop {
            if let Some(output) = executor.backend_mut().poll_readback(&mut readback).unwrap() {
                break output;
            }
            std::thread::yield_now();
        };
        assert_eq!(actual.len(), input_data.len());
        assert_eq!(actual[0..4], [255, 191, 127, 255]);
        assert_eq!(
            actual[(width * height * 4) as usize..][0..4],
            [243, 191, 127, 255]
        );
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            motionforge_gpu::SubmissionStatus::Ready
        );
    }
}
