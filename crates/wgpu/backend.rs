use crate::GraphicsContext;
use crate::WgpuBackendError;
use crate::storage::{BufferReadback, BufferReadbackTicket, StorageRuntime};
use fluxen_algorithms::{
    GAUSSIAN_HORIZONTAL_TILED_WGSL, GAUSSIAN_HORIZONTAL_WGSL, GAUSSIAN_VERTICAL_TILED_WGSL,
    GAUSSIAN_VERTICAL_WGSL, SOBEL_WGSL,
};
use fluxen_core::{
    BorderPolicy, Extent, FrameDesc, PixelFormat, ResourceDimension, Roi, TemporalFrameAction,
    TemporalRequirements, TemporalScheduleError, TemporalScheduler, TextureDesc, TileWindow,
    TimelineError,
};
use fluxen_gpu::{
    Access, AllocationCapabilities, AllocationReport, AllocationSlotId, Backend, BufferId,
    BufferUsage, GraphParameterSnapshot, HostTensorBridge, HostTensorPayload, MixedComputePass,
    Pass, PassId, PlanStep, RenderPlan, ReportUnavailable, ReportValue, ShaderId, SubmissionStatus,
    TensorConversionExecution, TensorConversionKind, TensorId, TensorLayout, TextureId,
    TextureResource, TileExecutionPlan, TilePassCompatibility,
};
use std::{
    collections::{HashMap, HashSet},
    error::Error,
    fmt,
    hash::{Hash, Hasher},
    ops::Range,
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

fn runtime_region_initial_end(
    plan: &RenderPlan,
    region: &fluxen_gpu::RuntimeRepeatRegion,
) -> Result<usize, WgpuBackendError> {
    runtime_region_pass_end(plan, &region.initial_passes, "initial")
}

fn runtime_region_repeat_end(
    plan: &RenderPlan,
    region: &fluxen_gpu::RuntimeRepeatRegion,
) -> Result<usize, WgpuBackendError> {
    runtime_region_pass_end(plan, &region.passes, "repeat")
}

fn runtime_region_pass_end(
    plan: &RenderPlan,
    passes: &[PassId],
    section: &str,
) -> Result<usize, WgpuBackendError> {
    let indices = passes
        .iter()
        .map(|pass_id| {
            plan.steps()
                .position(|step| step.pass_id() == Some(*pass_id))
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| WgpuBackendError::UnsupportedPass {
            label: format!("runtime repeat {section} passes are absent from the plan"),
        })?;
    indices
        .into_iter()
        .max()
        .ok_or_else(|| WgpuBackendError::UnsupportedPass {
            label: format!("runtime repeat {section} passes are empty"),
        })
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
        PixelFormat::R16Float => wgpu::TextureFormat::R16Float,
        PixelFormat::R32Float => wgpu::TextureFormat::R32Float,
    }
}

fn wgpu_sample_type(format: PixelFormat) -> wgpu::TextureSampleType {
    match format {
        PixelFormat::Rgba16 => wgpu::TextureSampleType::Uint,
        PixelFormat::Rgba8
        | PixelFormat::Rgba16Float
        | PixelFormat::Rgba32Float
        | PixelFormat::R16Float
        | PixelFormat::R32Float => wgpu::TextureSampleType::Float { filterable: false },
    }
}

fn wgpu_texture_usages(desc: TextureDesc) -> wgpu::TextureUsages {
    let mut usages = wgpu::TextureUsages::empty();
    if desc.usage.contains(fluxen_core::TextureUsage::SAMPLED) {
        usages |= wgpu::TextureUsages::TEXTURE_BINDING;
    }
    if desc.usage.contains(fluxen_core::TextureUsage::STORAGE) {
        usages |= wgpu::TextureUsages::STORAGE_BINDING;
    }
    if desc
        .usage
        .contains(fluxen_core::TextureUsage::COLOR_ATTACHMENT)
    {
        usages |= wgpu::TextureUsages::RENDER_ATTACHMENT;
    }
    if desc.usage.contains(fluxen_core::TextureUsage::COPY_DST) {
        usages |= wgpu::TextureUsages::COPY_DST;
    }
    if desc.usage.contains(fluxen_core::TextureUsage::COPY_SRC) {
        usages |= wgpu::TextureUsages::COPY_SRC;
    }
    usages | wgpu::TextureUsages::COPY_SRC
}

/// Completion token for a submitted wgpu command buffer.
pub struct WgpuSubmission {
    pub(crate) receiver: std::sync::mpsc::Receiver<()>,
    pub(crate) slot_id: u64,
    pub(crate) upload_buffers: Vec<wgpu::Buffer>,
}

/// Commands recorded for one in-flight frame.
pub struct WgpuEncoder {
    pub(crate) slot_id: u64,
    pub(crate) command: Option<wgpu::CommandEncoder>,
    pub(crate) upload_buffers: Vec<wgpu::Buffer>,
    pub(crate) allocation_logical_slot_reuse: usize,
    pub(crate) allocation_resource_handle_reuse: usize,
    pub(crate) tracks_graph_allocations: bool,
    pub(crate) pinned_readback_textures: HashSet<TextureId>,
    pub(crate) allow_transient_texture_aliasing: bool,
    pub(crate) skip_runtime_repeat_regions: bool,
    pub(crate) preserve_existing_buffers: bool,
    pub(crate) pass_filter: Option<HashSet<PassId>>,
    pub(crate) step_filter: Option<(usize, usize)>,
    pub(crate) retains_runtime_slot: bool,
    pub(crate) parameter_snapshot: Option<GraphParameterSnapshot>,
}

/// A typed readback request appended to one graph command submission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutputReadbackRequest {
    /// Read a two-dimensional graph texture into a tightly packed host buffer.
    Texture {
        /// Logical graph texture to copy.
        texture: TextureId,
        /// Texture width in texels.
        width: u32,
        /// Texture height in texels.
        height: u32,
    },
    /// Read a top-left-coordinate region of a two-dimensional graph texture.
    TextureRegion {
        /// Logical graph texture to copy.
        texture: TextureId,
        /// Expected full source texture width in texels.
        width: u32,
        /// Expected full source texture height in texels.
        height: u32,
        /// Non-empty region within the source texture.
        region: Roi,
    },
    /// Read a graph storage buffer range into a host buffer.
    Buffer {
        /// Logical graph buffer to copy.
        buffer: BufferId,
        /// Byte range to copy.
        range: Range<u64>,
    },
}

/// A readback ticket produced by one multi-output graph submission.
pub enum OutputReadbackTicket {
    /// Asynchronous texture readback.
    Texture(ReadbackTicket),
    /// Asynchronous regional texture readback.
    TextureRegion(ReadbackTicket),
    /// Asynchronous storage-buffer readback.
    Buffer(BufferReadbackTicket),
}

/// A completed typed readback from a multi-output graph submission.
pub enum OutputReadback {
    /// Tightly packed texture bytes.
    Texture(Vec<u8>),
    /// Tightly packed bytes for a requested texture region.
    TextureRegion(Vec<u8>),
    /// Storage-buffer bytes with their source offset.
    Buffer(BufferReadback),
}

struct HistorySeed {
    history_texture: TextureId,
    source: TextureId,
    destination: wgpu::Texture,
}

/// Per-frame state used by the bounded temporal executor.
pub struct TemporalExecution<'a> {
    /// Persistent history ring owned by the caller's temporal session.
    pub history: &'a mut GpuHistory,
    /// Logical history texture declared by the graph.
    pub history_texture: TextureId,
    /// Whether the current input must seed history before graph dispatch.
    pub seed_from_input: bool,
    /// Logical uploaded input texture used for seeding.
    pub input_texture: TextureId,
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
    pending_slot: Option<usize>,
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
        if let Some(slot) = self.pending_slot {
            return slot;
        }
        let slot = self.next_slot;
        self.pending_slot = Some(slot);
        slot
    }

    fn publish_write_slot(&mut self, slot: usize) {
        debug_assert_eq!(self.pending_slot, Some(slot));
        self.pending_slot = None;
        self.next_slot = (slot + 1) % self.textures.len();
        self.latest_slot = Some(slot);
    }

    fn cancel_pending_write(&mut self) {
        self.pending_slot = None;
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

    /// Returns mutable history state for the owning execution session.
    pub fn history_mut(&mut self) -> &mut GpuHistory {
        &mut self.history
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

    /// Records a GPU seed copy for a first or reset frame.
    pub fn seed_frame(
        &mut self,
        backend: &mut WgpuBackend,
        history_texture: TextureId,
        source: TextureId,
    ) -> Result<(), TemporalSessionError> {
        backend
            .prepare_history_seed(&mut self.history, history_texture, source)
            .map_err(TemporalSessionError::Backend)
    }

    /// Publishes a history slot after its command submission has completed.
    pub fn publish(&mut self, slot: usize) {
        self.history.publish_write_slot(slot);
    }

    /// Returns the requirements enforced by this temporal session.
    pub const fn requirements(&self) -> TemporalRequirements {
        self.scheduler.requirements()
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
    buffer_descs: HashMap<BufferId, fluxen_core::BufferDesc>,
    views: HashMap<TextureId, wgpu::TextureView>,
    texture_descs: HashMap<TextureId, TextureDesc>,
    texture_owners: HashMap<TextureId, TextureId>,
    transient_texture_aliases: HashSet<TextureId>,
    pinned_readback_textures: HashSet<TextureId>,
    persistent_textures: std::collections::HashSet<TextureId>,
    parameter_buffers: Vec<(usize, wgpu::Buffer)>,
    readback_leases: Arc<AtomicUsize>,
    completed: bool,
    runtime_leases: usize,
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

impl ReadbackTicket {
    /// Returns the exact descriptor-sized GPU staging allocation owned by this ticket.
    pub const fn staging_buffer_size_bytes(&self) -> u64 {
        if self.buffer.is_some() {
            self.buffer_size
        } else {
            0
        }
    }
}

struct PendingHostTensorReadback {
    tensor: TensorId,
    descriptor: fluxen_gpu::TensorDescriptor,
    ticket: ReadbackTicket,
    armed: bool,
}

/// wgpu host-staging bridge for the executable RGBA32F image/tensor boundary.
///
/// The bridge appends a texture-to-staging copy to the caller's encoder, arms the asynchronous
/// map only after that encoder is submitted, and retains the ticket until the mapped bytes have
/// been consumed. Provider output is uploaded through a staging buffer and copied into the suffix
/// texture by the same suffix encoder.
pub struct WgpuHostTensorBridge {
    pending_readback: Option<PendingHostTensorReadback>,
}

impl WgpuHostTensorBridge {
    /// Creates an empty wgpu host-staging bridge.
    pub const fn new() -> Self {
        Self {
            pending_readback: None,
        }
    }
}

impl Default for WgpuHostTensorBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl HostTensorBridge<WgpuBackend> for WgpuHostTensorBridge {
    type Error = WgpuBackendError;

    fn prepare_read_tensor(
        &mut self,
        backend: &mut WgpuBackend,
        conversion: &TensorConversionExecution,
        encoder: &mut WgpuEncoder,
    ) -> Result<(), Self::Error> {
        if conversion.kind != TensorConversionKind::ImageToTensor {
            return Err(WgpuBackendError::UnsupportedTensorConversion {
                label: conversion.label.clone(),
                kind: conversion.kind,
                reason: "the wgpu host bridge prepares only image-to-tensor readbacks",
            });
        }
        if self.pending_readback.is_some() {
            return Err(WgpuBackendError::HostTensorBridgeAlreadyPending);
        }
        validate_rgba32f_host_conversion(conversion)?;
        let ticket = backend.append_rgba32_float_readback(encoder, conversion)?;
        self.pending_readback = Some(PendingHostTensorReadback {
            tensor: conversion.tensor,
            descriptor: conversion.tensor_desc.clone(),
            ticket,
            armed: false,
        });
        Ok(())
    }

    fn read_tensor(
        &mut self,
        _backend: &mut WgpuBackend,
        _conversion: &TensorConversionExecution,
    ) -> Result<HostTensorPayload, Self::Error> {
        Err(WgpuBackendError::HostTensorBridgeNotPrepared)
    }

    fn poll_read_tensor(
        &mut self,
        backend: &mut WgpuBackend,
        conversion: &TensorConversionExecution,
    ) -> Result<Option<HostTensorPayload>, Self::Error> {
        let pending = self
            .pending_readback
            .as_mut()
            .ok_or(WgpuBackendError::HostTensorBridgeNotPrepared)?;
        if pending.tensor != conversion.tensor {
            return Err(WgpuBackendError::HostTensorBridgeTensorMismatch {
                expected: pending.tensor,
                actual: conversion.tensor,
            });
        }
        if !pending.armed {
            backend.arm_readback(&mut pending.ticket);
            pending.armed = true;
        }
        let Some(bytes) = backend.poll_readback(&mut pending.ticket)? else {
            return Ok(None);
        };
        let pending = self
            .pending_readback
            .take()
            .expect("pending readback remains present until completion");
        HostTensorPayload::new(pending.tensor, pending.descriptor, bytes)
            .map(Some)
            .map_err(WgpuBackendError::HostTensorPayload)
    }

    fn write_tensor(
        &mut self,
        backend: &mut WgpuBackend,
        conversion: &TensorConversionExecution,
        payload: &HostTensorPayload,
        encoder: &mut WgpuEncoder,
    ) -> Result<(), Self::Error> {
        if conversion.kind != TensorConversionKind::TensorToImage {
            return Err(WgpuBackendError::UnsupportedTensorConversion {
                label: conversion.label.clone(),
                kind: conversion.kind,
                reason: "the wgpu host bridge writes only tensor-to-image uploads",
            });
        }
        validate_rgba32f_host_conversion(conversion)?;
        if payload.tensor() != conversion.tensor {
            return Err(WgpuBackendError::HostTensorBridgeTensorMismatch {
                expected: conversion.tensor,
                actual: payload.tensor(),
            });
        }
        if payload.descriptor() != &conversion.tensor_desc {
            return Err(WgpuBackendError::HostTensorPayload(
                fluxen_gpu::HostTensorPayloadError::InvalidDescriptor(
                    fluxen_gpu::TensorDescriptorError::NonContiguousStrides {
                        expected: conversion.tensor_desc.strides.clone(),
                        actual: payload.descriptor().strides.clone(),
                    },
                ),
            ));
        }
        backend.append_rgba32_float_upload(encoder, conversion, payload.bytes())
    }
}

impl HostTensorBridge<&mut WgpuBackend> for WgpuHostTensorBridge {
    type Error = WgpuBackendError;

    fn prepare_read_tensor(
        &mut self,
        backend: &mut &mut WgpuBackend,
        conversion: &TensorConversionExecution,
        encoder: &mut WgpuEncoder,
    ) -> Result<(), Self::Error> {
        <Self as HostTensorBridge<WgpuBackend>>::prepare_read_tensor(
            self,
            &mut **backend,
            conversion,
            encoder,
        )
    }

    fn read_tensor(
        &mut self,
        backend: &mut &mut WgpuBackend,
        conversion: &TensorConversionExecution,
    ) -> Result<HostTensorPayload, Self::Error> {
        <Self as HostTensorBridge<WgpuBackend>>::read_tensor(self, &mut **backend, conversion)
    }

    fn poll_read_tensor(
        &mut self,
        backend: &mut &mut WgpuBackend,
        conversion: &TensorConversionExecution,
    ) -> Result<Option<HostTensorPayload>, Self::Error> {
        <Self as HostTensorBridge<WgpuBackend>>::poll_read_tensor(self, &mut **backend, conversion)
    }

    fn write_tensor(
        &mut self,
        backend: &mut &mut WgpuBackend,
        conversion: &TensorConversionExecution,
        payload: &HostTensorPayload,
        encoder: &mut WgpuEncoder,
    ) -> Result<(), Self::Error> {
        <Self as HostTensorBridge<WgpuBackend>>::write_tensor(
            self,
            &mut **backend,
            conversion,
            payload,
            encoder,
        )
    }
}

fn validate_rgba32f_host_conversion(
    conversion: &TensorConversionExecution,
) -> Result<(), WgpuBackendError> {
    if conversion.texture_desc.format != PixelFormat::Rgba32Float {
        return Err(WgpuBackendError::UnsupportedTensorConversion {
            label: conversion.label.clone(),
            kind: conversion.kind,
            reason: "WgpuHostTensorBridge currently supports only RGBA32F textures",
        });
    }
    if conversion.tensor_desc.layout != TensorLayout::NHWC {
        return Err(WgpuBackendError::UnsupportedHostTensorLayout {
            layout: conversion.tensor_desc.layout.clone(),
        });
    }
    Ok(())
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
    abandoned_submissions: Vec<WgpuSubmission>,
    next_slot_id: u64,
    active_slot_id: Option<u64>,
    max_in_flight: usize,
    texture_pool: HashMap<TextureDesc, Vec<wgpu::Texture>>,
    parameter_pool: HashMap<usize, Vec<wgpu::Buffer>>,
    readback_pool: HashMap<u64, Vec<wgpu::Buffer>>,
    idle_pool_budget_bytes: Option<u64>,
    known_idle_pool_payload_bytes: u64,
    history_bindings: HashMap<TextureId, GpuHistory>,
    pending_history_seed: Option<HistorySeed>,
    pub(crate) storage_runtime: StorageRuntime,
    last_allocation_report: AllocationReport,
    #[cfg(feature = "internal-candidate-tests")]
    fail_next_submit_for_test: bool,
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

        for (input_format, output_format, max_reads) in [
            (PixelFormat::Rgba8, PixelFormat::R32Float, 4),
            (PixelFormat::Rgba32Float, PixelFormat::R32Float, 4),
            (PixelFormat::R32Float, PixelFormat::Rgba8, 1),
        ] {
            for extra_count in 0..max_reads {
                let extras = vec![wgpu::TextureViewDimension::D2; extra_count];
                bind_group_layouts.insert(
                    BindGroupLayoutKey {
                        dimension: ResourceDimension::D2,
                        input_format,
                        output_format,
                        extra_dimensions: vec![ResourceDimension::D2; extra_count],
                    },
                    create_bind_group_layout(
                        input_format,
                        output_format,
                        wgpu::TextureViewDimension::D2,
                        &extras,
                    ),
                );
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
            abandoned_submissions: Vec::new(),
            next_slot_id: 0,
            active_slot_id: None,
            max_in_flight: 3,
            texture_pool: HashMap::new(),
            parameter_pool: HashMap::new(),
            readback_pool: HashMap::new(),
            idle_pool_budget_bytes: None,
            known_idle_pool_payload_bytes: 0,
            history_bindings: HashMap::new(),
            pending_history_seed: None,
            storage_runtime: StorageRuntime::new(),
            last_allocation_report: AllocationReport::unavailable_with(
                AllocationCapabilities::resource_handles_only(),
            ),
            #[cfg(feature = "internal-candidate-tests")]
            fail_next_submit_for_test: false,
        })
    }

    #[cfg(feature = "internal-candidate-tests")]
    /// Rejects the next encoded submission before it reaches the wgpu queue.
    pub fn fail_next_submit_for_test(&mut self) {
        self.fail_next_submit_for_test = true;
    }

    /// Checks whether a compiled plan fits this adapter's dispatch and resource limits.
    ///
    /// This performs no graph-resource allocation or command submission and can be used before
    /// starting input or scratch I/O for a job whose device requirements are known.
    pub fn preflight_plan_capabilities(&self, plan: &RenderPlan) -> Result<(), WgpuBackendError> {
        self.validate_plan_dispatch_limits(plan)?;
        self.validate_plan_resource_limits(plan)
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
            pending_slot: None,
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
        history.publish_write_slot(slot);
        Ok(slot)
    }

    /// Reserves a history destination for the current frame without publishing it.
    pub fn prepare_history_seed(
        &mut self,
        history: &mut GpuHistory,
        history_texture: TextureId,
        source: TextureId,
    ) -> Result<(), WgpuBackendError> {
        let slot = history.reserve_write_slot();
        self.pending_history_seed = Some(HistorySeed {
            history_texture,
            source,
            destination: history.textures[slot].clone(),
        });
        self.history_bindings
            .insert(history_texture, history.clone());
        Ok(())
    }

    /// Copies a completed frame into a reserved history slot without publishing it.
    pub fn copy_texture_to_history_pending(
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
        if !source_desc.has_same_layout(history.descriptor) {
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

    /// Sets the maximum known GPU payload retained by idle resource pools.
    ///
    /// If the new finite limit is below the current known pool payload, all idle GPU resource
    /// pools are cleared. Active frames, outstanding tickets, driver-private overhead, and host
    /// allocations are not included in this limit.
    pub fn set_idle_pool_budget_bytes(&mut self, budget_bytes: Option<u64>) {
        self.idle_pool_budget_bytes = budget_bytes;
        if budget_bytes.is_some_and(|budget| self.known_idle_pool_payload_bytes > budget) {
            self.texture_pool.clear();
            self.parameter_pool.clear();
            self.readback_pool.clear();
            self.storage_runtime.clear_idle_pools();
            self.known_idle_pool_payload_bytes = 0;
        }
    }

    /// Returns the known packed payload retained across all idle GPU resource pools.
    ///
    /// This is a logical size estimate. It excludes allocation alignment, host memory, active
    /// resources, and driver-private overhead.
    pub const fn known_idle_pool_payload_bytes(&self) -> u64 {
        self.known_idle_pool_payload_bytes
    }

    pub(crate) fn admit_idle_pool_resource(&mut self, bytes: u64) -> bool {
        let Some(total) = self.known_idle_pool_payload_bytes.checked_add(bytes) else {
            return false;
        };
        if self
            .idle_pool_budget_bytes
            .is_some_and(|budget| total > budget)
        {
            return false;
        }
        self.known_idle_pool_payload_bytes = total;
        true
    }

    pub(crate) fn release_idle_pool_resource(&mut self, bytes: u64) {
        self.known_idle_pool_payload_bytes = self
            .known_idle_pool_payload_bytes
            .checked_sub(bytes)
            .expect("idle pool payload accounting must match pooled resources");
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
        self.execute_with_readback_and_parameters(
            frame,
            plan,
            texture,
            width,
            height,
            GraphParameterSnapshot::default(),
        )
    }

    /// Executes a plan with immutable frame-scoped parameter values and appends its readback to
    /// the same command submission.
    pub fn execute_with_readback_and_parameters(
        &mut self,
        frame: &FrameDesc,
        plan: &RenderPlan,
        texture: TextureId,
        width: u32,
        height: u32,
        snapshot: GraphParameterSnapshot,
    ) -> Result<(WgpuSubmission, ReadbackTicket), WgpuBackendError> {
        plan.validate_parameter_snapshot(&snapshot)
            .map_err(WgpuBackendError::GraphParameter)?;
        let mut encoder = <Self as Backend>::begin_frame(self, frame)?;
        encoder.parameter_snapshot = (!snapshot.is_empty()).then_some(snapshot);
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

    /// Executes a graph and appends every requested output readback before one queue submit.
    ///
    /// The returned tickets retain the request order. Texture and storage-buffer copies share
    /// the same command encoder and completion token, so callers can retire the complete output
    /// batch atomically without submitting once per output.
    /// Requested textures are pinned for readback. Unrequested transient textures may share
    /// their allocation slots, so a later readback of one returns
    /// [`WgpuBackendError::TransientTextureAliased`]. Include every texture needed after submit
    /// in `requests`.
    pub fn execute_with_output_readbacks(
        &mut self,
        frame: &FrameDesc,
        plan: &RenderPlan,
        requests: &[OutputReadbackRequest],
    ) -> Result<(WgpuSubmission, Vec<OutputReadbackTicket>), WgpuBackendError> {
        self.execute_with_output_readbacks_and_parameters(
            frame,
            plan,
            requests,
            GraphParameterSnapshot::default(),
        )
    }

    /// Executes a graph with immutable frame-scoped parameter values and appends all requested
    /// readbacks before one queue submission.
    pub fn execute_with_output_readbacks_and_parameters(
        &mut self,
        frame: &FrameDesc,
        plan: &RenderPlan,
        requests: &[OutputReadbackRequest],
        snapshot: GraphParameterSnapshot,
    ) -> Result<(WgpuSubmission, Vec<OutputReadbackTicket>), WgpuBackendError> {
        plan.validate_parameter_snapshot(&snapshot)
            .map_err(WgpuBackendError::GraphParameter)?;
        let mut encoder = <Self as Backend>::begin_frame(self, frame)?;
        encoder.parameter_snapshot = (!snapshot.is_empty()).then_some(snapshot);
        encoder.allow_transient_texture_aliasing = true;
        if !plan.runtime_repeat_regions().is_empty() {
            encoder.skip_runtime_repeat_regions = true;
            encoder.retains_runtime_slot = true;
        }
        for request in requests {
            if let OutputReadbackRequest::Texture { texture, .. }
            | OutputReadbackRequest::TextureRegion { texture, .. } = request
            {
                encoder.pinned_readback_textures.insert(*texture);
            }
        }
        if let Err(error) = <Self as Backend>::execute_plan(self, plan, &mut encoder) {
            <Self as Backend>::abort(self, encoder);
            return Err(error);
        }

        let mut tickets = Vec::with_capacity(requests.len());
        for request in requests {
            let ticket = match request {
                OutputReadbackRequest::Texture {
                    texture,
                    width,
                    height,
                } => {
                    let (ticket, layout) = match self.prepare_readback_for_slot(
                        encoder.slot_id,
                        *texture,
                        *width,
                        *height,
                        1,
                    ) {
                        Ok(prepared) => prepared,
                        Err(error) => {
                            <Self as Backend>::abort(self, encoder);
                            return Err(error);
                        }
                    };
                    if let Err(error) = self.append_readback_copy(
                        &mut encoder,
                        *texture,
                        wgpu::Extent3d {
                            width: *width,
                            height: *height,
                            depth_or_array_layers: 1,
                        },
                        layout,
                        &ticket,
                    ) {
                        <Self as Backend>::abort(self, encoder);
                        return Err(error);
                    }
                    OutputReadbackTicket::Texture(ticket)
                }
                OutputReadbackRequest::TextureRegion {
                    texture,
                    width,
                    height,
                    region,
                } => {
                    let (ticket, layout) = match self.prepare_region_readback_for_slot(
                        encoder.slot_id,
                        *texture,
                        *width,
                        *height,
                        *region,
                    ) {
                        Ok(prepared) => prepared,
                        Err(error) => {
                            <Self as Backend>::abort(self, encoder);
                            return Err(error);
                        }
                    };
                    if let Err(error) = self.append_readback_copy_at(
                        &mut encoder,
                        *texture,
                        wgpu::Origin3d {
                            x: region.x,
                            y: region.y,
                            z: 0,
                        },
                        wgpu::Extent3d {
                            width: region.width,
                            height: region.height,
                            depth_or_array_layers: 1,
                        },
                        layout,
                        &ticket,
                    ) {
                        <Self as Backend>::abort(self, encoder);
                        return Err(error);
                    }
                    OutputReadbackTicket::TextureRegion(ticket)
                }
                OutputReadbackRequest::Buffer { buffer, range } => {
                    let ticket = match self.append_graph_buffer_readback(
                        &mut encoder,
                        *buffer,
                        range.clone(),
                    ) {
                        Ok(ticket) => ticket,
                        Err(error) => {
                            <Self as Backend>::abort(self, encoder);
                            return Err(error);
                        }
                    };
                    OutputReadbackTicket::Buffer(ticket)
                }
            };
            tickets.push(ticket);
        }

        let submission = <Self as Backend>::submit(self, encoder)?;
        for ticket in &mut tickets {
            match ticket {
                OutputReadbackTicket::Texture(ticket)
                | OutputReadbackTicket::TextureRegion(ticket) => self.arm_readback(ticket),
                OutputReadbackTicket::Buffer(ticket) => self.arm_buffer_readback(ticket),
            }
        }
        Ok((submission, tickets))
    }

    /// Executes a graph once and retains its frame resources for paged buffer readback.
    pub fn execute_for_buffer_output_stream(
        &mut self,
        frame: &FrameDesc,
        plan: &RenderPlan,
    ) -> Result<WgpuSubmission, WgpuBackendError> {
        if !plan.runtime_repeat_regions().is_empty() {
            return Err(WgpuBackendError::UnsupportedPass {
                label:
                    "runtime repeat plans must enter buffer streaming through GraphSession stages"
                        .into(),
            });
        }
        let mut encoder = <Self as Backend>::begin_frame(self, frame)?;
        encoder.allow_transient_texture_aliasing = true;
        if let Err(error) = <Self as Backend>::execute_plan(self, plan, &mut encoder) {
            <Self as Backend>::abort(self, encoder);
            return Err(error);
        }
        encoder.retains_runtime_slot = true;
        <Self as Backend>::submit(self, encoder)
    }

    /// Copies one aligned range from a completed graph buffer without re-executing the plan.
    pub fn submit_buffer_output_range(
        &mut self,
        frame: &FrameDesc,
        previous: &WgpuSubmission,
        buffer: BufferId,
        range: Range<u64>,
    ) -> Result<(WgpuSubmission, BufferReadbackTicket), WgpuBackendError> {
        let mut encoder = self.begin_runtime_encoder(frame, previous.slot_id)?;
        let mut ticket = match self.append_graph_buffer_readback(&mut encoder, buffer, range) {
            Ok(ticket) => ticket,
            Err(error) => {
                <Self as Backend>::abort(self, encoder);
                return Err(error);
            }
        };
        let submission = <Self as Backend>::submit(self, encoder)?;
        self.arm_buffer_readback(&mut ticket);
        Ok((submission, ticket))
    }

    /// Executes the graph prefix through the initial condition check for one runtime region.
    pub fn execute_runtime_repeat_initial_segment(
        &mut self,
        frame: &FrameDesc,
        plan: &RenderPlan,
        region_index: usize,
        pinned_readback_textures: &[TextureId],
    ) -> Result<(WgpuSubmission, OutputReadbackTicket), WgpuBackendError> {
        let region = plan
            .runtime_repeat_regions()
            .get(region_index)
            .ok_or_else(|| WgpuBackendError::UnsupportedPass {
                label: "runtime repeat region index is outside the plan".into(),
            })?;
        let end = runtime_region_initial_end(plan, region)? + 1;
        let mut encoder = <Self as Backend>::begin_frame(self, frame)?;
        encoder.allow_transient_texture_aliasing = true;
        encoder
            .pinned_readback_textures
            .extend(pinned_readback_textures.iter().copied());
        self.frames
            .get_mut(&encoder.slot_id)
            .ok_or(WgpuBackendError::NoActiveFrame)?
            .pinned_readback_textures
            .extend(pinned_readback_textures.iter().copied());
        encoder.skip_runtime_repeat_regions = true;
        encoder.step_filter = Some((0, end));
        if let Err(error) = <Self as Backend>::execute_plan(self, plan, &mut encoder) {
            <Self as Backend>::abort(self, encoder);
            return Err(error);
        }
        let ticket = match self.append_graph_buffer_readback(
            &mut encoder,
            region.condition_buffer,
            region.condition_offset..region.condition_offset + 4,
        ) {
            Ok(ticket) => ticket,
            Err(error) => {
                <Self as Backend>::abort(self, encoder);
                return Err(error);
            }
        };
        encoder.retains_runtime_slot = true;
        let submission = <Self as Backend>::submit(self, encoder)?;
        let mut ticket = OutputReadbackTicket::Buffer(ticket);
        self.arm_buffer_readback(match &mut ticket {
            OutputReadbackTicket::Buffer(ticket) => ticket,
            OutputReadbackTicket::Texture(_) | OutputReadbackTicket::TextureRegion(_) => {
                unreachable!()
            }
        });
        Ok((submission, ticket))
    }

    /// Releases a retained runtime-loop frame when its initial status is already terminal.
    pub fn release_runtime_slot(&mut self, submission: &WgpuSubmission) {
        if let Some(resources) = self.frames.get_mut(&submission.slot_id) {
            resources.runtime_leases = resources.runtime_leases.saturating_sub(1);
        }
        self.recycle_slot(submission.slot_id);
    }

    /// Retires a failed session submission after its queue completion callback arrives.
    pub fn abandon_submission(&mut self, submission: WgpuSubmission, retained_runtime_slot: bool) {
        if retained_runtime_slot && let Some(resources) = self.frames.get_mut(&submission.slot_id) {
            resources.runtime_leases = resources.runtime_leases.saturating_sub(1);
        }
        self.abandoned_submissions.push(submission);
        self.poll_abandoned_submissions();
    }

    fn poll_abandoned_submissions(&mut self) {
        if self.abandoned_submissions.is_empty()
            || self.context.device().poll(wgpu::PollType::Poll).is_err()
        {
            return;
        }
        let mut pending = Vec::new();
        for mut submission in std::mem::take(&mut self.abandoned_submissions) {
            match submission.receiver.try_recv() {
                Ok(()) => {
                    submission.upload_buffers.clear();
                    self.mark_submission_complete(submission.slot_id);
                }
                Err(std::sync::mpsc::TryRecvError::Empty)
                | Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    pending.push(submission);
                }
            }
        }
        self.abandoned_submissions = pending;
    }

    /// Submits one bounded repeat group and asynchronously reads its continuation status.
    pub fn submit_runtime_repeat_group(
        &mut self,
        frame: &FrameDesc,
        plan: &RenderPlan,
        region_index: usize,
        previous: &WgpuSubmission,
        chunks: u32,
    ) -> Result<(WgpuSubmission, OutputReadbackTicket), WgpuBackendError> {
        let region = plan
            .runtime_repeat_regions()
            .get(region_index)
            .ok_or_else(|| WgpuBackendError::UnsupportedPass {
                label: "runtime repeat region index is outside the plan".into(),
            })?;
        let mut encoder = self.begin_runtime_encoder(frame, previous.slot_id)?;
        encoder.pass_filter = Some(region.passes.iter().copied().collect());
        for _ in 0..chunks {
            if let Err(error) = self.execute_plan(plan, &mut encoder) {
                <Self as Backend>::abort(self, encoder);
                return Err(error);
            }
        }
        let ticket = match self.append_graph_buffer_readback(
            &mut encoder,
            region.condition_buffer,
            region.condition_offset..region.condition_offset + 4,
        ) {
            Ok(ticket) => OutputReadbackTicket::Buffer(ticket),
            Err(error) => {
                <Self as Backend>::abort(self, encoder);
                return Err(error);
            }
        };
        let submission = self.submit(encoder)?;
        let mut ticket = ticket;
        match &mut ticket {
            OutputReadbackTicket::Texture(ticket) | OutputReadbackTicket::TextureRegion(ticket) => {
                self.arm_readback(ticket)
            }
            OutputReadbackTicket::Buffer(ticket) => self.arm_buffer_readback(ticket),
        }
        Ok((submission, ticket))
    }

    /// Submits the passes after a converged repeat region and asynchronously reads outputs.
    pub fn submit_runtime_repeat_suffix(
        &mut self,
        frame: &FrameDesc,
        plan: &RenderPlan,
        region_index: usize,
        next_region_index: Option<usize>,
        previous: &WgpuSubmission,
        requests: &[OutputReadbackRequest],
    ) -> Result<(WgpuSubmission, Vec<OutputReadbackTicket>), WgpuBackendError> {
        let region = plan
            .runtime_repeat_regions()
            .get(region_index)
            .ok_or_else(|| WgpuBackendError::UnsupportedPass {
                label: "runtime repeat region index is outside the plan".into(),
            })?;
        let start = runtime_region_repeat_end(plan, region)? + 1;
        let (end, status_region) = match next_region_index {
            Some(next_index) if next_index == region_index + 1 => {
                let next = plan
                    .runtime_repeat_regions()
                    .get(next_index)
                    .ok_or_else(|| WgpuBackendError::UnsupportedPass {
                        label: "next runtime repeat region index is outside the plan".into(),
                    })?;
                (runtime_region_initial_end(plan, next)? + 1, Some(next))
            }
            Some(_) => {
                return Err(WgpuBackendError::UnsupportedPass {
                    label: "runtime repeat regions must execute in plan order".into(),
                });
            }
            None => (plan.steps().len(), None),
        };
        if start > end || (status_region.is_some() && !requests.is_empty()) {
            return Err(WgpuBackendError::UnsupportedPass {
                label: "runtime repeat segment boundaries are invalid".into(),
            });
        }
        let mut encoder = self.begin_runtime_encoder(frame, previous.slot_id)?;
        encoder.skip_runtime_repeat_regions = true;
        encoder.step_filter = Some((start, end));
        if let Some(next) = status_region {
            if let Err(error) = self.execute_plan(plan, &mut encoder) {
                <Self as Backend>::abort(self, encoder);
                return Err(error);
            }
            let ticket = match self.append_graph_buffer_readback(
                &mut encoder,
                next.condition_buffer,
                next.condition_offset..next.condition_offset + 4,
            ) {
                Ok(ticket) => ticket,
                Err(error) => {
                    <Self as Backend>::abort(self, encoder);
                    return Err(error);
                }
            };
            let submission = <Self as Backend>::submit(self, encoder)?;
            let mut ticket = OutputReadbackTicket::Buffer(ticket);
            self.arm_buffer_readback(match &mut ticket {
                OutputReadbackTicket::Buffer(ticket) => ticket,
                OutputReadbackTicket::Texture(_) | OutputReadbackTicket::TextureRegion(_) => {
                    unreachable!()
                }
            });
            return Ok((submission, vec![ticket]));
        }
        for request in requests {
            if let OutputReadbackRequest::Texture { texture, .. }
            | OutputReadbackRequest::TextureRegion { texture, .. } = request
            {
                encoder.pinned_readback_textures.insert(*texture);
                self.frames
                    .get_mut(&encoder.slot_id)
                    .ok_or(WgpuBackendError::NoActiveFrame)?
                    .pinned_readback_textures
                    .insert(*texture);
            }
        }
        self.execute_plan(plan, &mut encoder)?;
        let mut tickets = Vec::with_capacity(requests.len());
        for request in requests {
            let ticket = match request {
                OutputReadbackRequest::Texture {
                    texture,
                    width,
                    height,
                } => {
                    let (ticket, layout) = self.prepare_readback_for_slot(
                        previous.slot_id,
                        *texture,
                        *width,
                        *height,
                        1,
                    )?;
                    self.append_readback_copy(
                        &mut encoder,
                        *texture,
                        wgpu::Extent3d {
                            width: *width,
                            height: *height,
                            depth_or_array_layers: 1,
                        },
                        layout,
                        &ticket,
                    )?;
                    OutputReadbackTicket::Texture(ticket)
                }
                OutputReadbackRequest::TextureRegion {
                    texture,
                    width,
                    height,
                    region,
                } => {
                    let (ticket, layout) = self.prepare_region_readback_for_slot(
                        previous.slot_id,
                        *texture,
                        *width,
                        *height,
                        *region,
                    )?;
                    self.append_readback_copy_at(
                        &mut encoder,
                        *texture,
                        wgpu::Origin3d {
                            x: region.x,
                            y: region.y,
                            z: 0,
                        },
                        wgpu::Extent3d {
                            width: region.width,
                            height: region.height,
                            depth_or_array_layers: 1,
                        },
                        layout,
                        &ticket,
                    )?;
                    OutputReadbackTicket::TextureRegion(ticket)
                }
                OutputReadbackRequest::Buffer { buffer, range } => OutputReadbackTicket::Buffer(
                    self.append_graph_buffer_readback(&mut encoder, *buffer, range.clone())?,
                ),
            };
            tickets.push(ticket);
        }
        let submission = self.submit(encoder)?;
        for ticket in &mut tickets {
            match ticket {
                OutputReadbackTicket::Texture(ticket)
                | OutputReadbackTicket::TextureRegion(ticket) => self.arm_readback(ticket),
                OutputReadbackTicket::Buffer(ticket) => self.arm_buffer_readback(ticket),
            }
        }
        Ok((submission, tickets))
    }

    fn begin_runtime_encoder(
        &mut self,
        frame: &FrameDesc,
        slot_id: u64,
    ) -> Result<WgpuEncoder, WgpuBackendError> {
        frame.validate().map_err(WgpuBackendError::InvalidFrame)?;
        let resources = self
            .frames
            .get_mut(&slot_id)
            .ok_or(WgpuBackendError::NoActiveFrame)?;
        resources.completed = false;
        self.active_slot_id = Some(slot_id);
        Ok(WgpuEncoder {
            slot_id,
            command: Some(self.context.device().create_command_encoder(
                &wgpu::CommandEncoderDescriptor {
                    label: Some("motionforge.runtime-repeat.encoder"),
                },
            )),
            upload_buffers: Vec::new(),
            allocation_logical_slot_reuse: 0,
            allocation_resource_handle_reuse: 0,
            tracks_graph_allocations: true,
            pinned_readback_textures: resources.pinned_readback_textures.clone(),
            allow_transient_texture_aliasing: true,
            skip_runtime_repeat_regions: false,
            preserve_existing_buffers: true,
            pass_filter: None,
            step_filter: None,
            retains_runtime_slot: false,
            parameter_snapshot: None,
        })
    }

    /// Polls one typed output ticket without blocking.
    pub fn poll_output_readback(
        &mut self,
        ticket: &mut OutputReadbackTicket,
    ) -> Result<Option<OutputReadback>, WgpuBackendError> {
        match ticket {
            OutputReadbackTicket::Texture(ticket) => self
                .poll_readback(ticket)
                .map(|value| value.map(OutputReadback::Texture)),
            OutputReadbackTicket::TextureRegion(ticket) => self
                .poll_readback(ticket)
                .map(|value| value.map(OutputReadback::TextureRegion)),
            OutputReadbackTicket::Buffer(ticket) => self
                .poll_buffer_readback(ticket)
                .map(|value| value.map(OutputReadback::Buffer)),
        }
    }

    /// Executes one graph frame with a bounded GPU history commit in the same submission.
    pub fn execute_temporal_with_readback(
        &mut self,
        frame: &FrameDesc,
        plan: &RenderPlan,
        texture: TextureId,
        extent: (u32, u32),
        execution: TemporalExecution<'_>,
    ) -> Result<(WgpuSubmission, ReadbackTicket, usize), WgpuBackendError> {
        let (width, height) = extent;
        let TemporalExecution {
            history,
            history_texture,
            seed_from_input,
            input_texture,
        } = execution;
        let mut encoder = <Self as Backend>::begin_frame(self, frame)?;
        if seed_from_input {
            self.prepare_history_seed(history, history_texture, input_texture)?;
        }
        if let Err(error) = <Self as Backend>::execute_plan(self, plan, &mut encoder) {
            history.cancel_pending_write();
            self.pending_history_seed = None;
            <Self as Backend>::abort(self, encoder);
            return Err(error);
        }
        self.pending_history_seed = None;
        let (mut ticket, layout) =
            match self.prepare_readback_for_slot(encoder.slot_id, texture, width, height, 1) {
                Ok(prepared) => prepared,
                Err(error) => {
                    history.cancel_pending_write();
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
            history.cancel_pending_write();
            <Self as Backend>::abort(self, encoder);
            return Err(error);
        }
        let slot = match self.copy_texture_to_history_pending(&mut encoder, texture, history) {
            Ok(slot) => slot,
            Err(error) => {
                history.cancel_pending_write();
                <Self as Backend>::abort(self, encoder);
                return Err(error);
            }
        };
        let submission = match <Self as Backend>::submit(self, encoder) {
            Ok(submission) => submission,
            Err(error) => {
                history.cancel_pending_write();
                return Err(error);
            }
        };
        self.arm_readback(&mut ticket);
        Ok((submission, ticket, slot))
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
    ///
    /// Returns [`WgpuBackendError::TransientTextureAliased`] if this logical texture shared a
    /// transient allocation with another texture during `execute_with_output_readbacks`.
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
        let desc = self.readback_texture_descriptor(slot_id, texture)?;
        if (width, height, depth) != (desc.extent.width, desc.extent.height, desc.extent.depth) {
            return Err(WgpuBackendError::ReadbackExtent {
                texture,
                expected: desc.extent,
                actual: fluxen_core::Extent::new_3d(width, height, depth),
            });
        }
        self.allocate_readback_for_slot(slot_id, texture, desc.format, width, height, depth)
    }

    fn prepare_region_readback_for_slot(
        &mut self,
        slot_id: u64,
        texture: TextureId,
        source_width: u32,
        source_height: u32,
        region: Roi,
    ) -> Result<(ReadbackTicket, wgpu::TexelCopyBufferLayout), WgpuBackendError> {
        let desc = self.readback_texture_descriptor(slot_id, texture)?;
        if (source_width, source_height) != (desc.extent.width, desc.extent.height) {
            return Err(WgpuBackendError::ReadbackExtent {
                texture,
                expected: desc.extent,
                actual: fluxen_core::Extent::new_2d(source_width, source_height),
            });
        }
        let (end_x, end_y) =
            region
                .end()
                .map_err(|_| WgpuBackendError::ReadbackRegionOutOfBounds {
                    texture,
                    region,
                    source_extent: desc.extent,
                })?;
        if region.width == 0
            || region.height == 0
            || end_x > source_width
            || end_y > source_height
            || desc.extent.depth != 1
        {
            return Err(WgpuBackendError::ReadbackRegionOutOfBounds {
                texture,
                region,
                source_extent: desc.extent,
            });
        }
        self.allocate_readback_for_slot(
            slot_id,
            texture,
            desc.format,
            region.width,
            region.height,
            1,
        )
    }

    fn readback_texture_descriptor(
        &self,
        slot_id: u64,
        texture: TextureId,
    ) -> Result<TextureDesc, WgpuBackendError> {
        if self
            .frames
            .get(&slot_id)
            .is_some_and(|resources| resources.transient_texture_aliases.contains(&texture))
        {
            return Err(WgpuBackendError::TransientTextureAliased { texture });
        }
        self.frames
            .get(&slot_id)
            .and_then(|resources| resources.texture_descs.get(&texture))
            .copied()
            .ok_or(WgpuBackendError::UnknownTexture { texture })
    }

    fn allocate_readback_for_slot(
        &mut self,
        slot_id: u64,
        texture: TextureId,
        format: PixelFormat,
        width: u32,
        height: u32,
        depth: u32,
    ) -> Result<(ReadbackTicket, wgpu::TexelCopyBufferLayout), WgpuBackendError> {
        let bytes_per_texel = format.bytes_per_texel();
        let bytes_per_row = width
            .checked_mul(bytes_per_texel as u32)
            .ok_or(WgpuBackendError::ReadbackTooLarge { texture })?;
        let padded_bytes_per_row = bytes_per_row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer_size = padded_bytes_per_row as u64 * height as u64 * depth as u64;
        let readback =
            if let Some(buffer) = self.readback_pool.get_mut(&buffer_size).and_then(Vec::pop) {
                self.release_idle_pool_resource(buffer_size);
                buffer
            } else {
                self.context
                    .device()
                    .create_buffer(&wgpu::BufferDescriptor {
                        label: Some("motionforge.plan.readback"),
                        size: buffer_size,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    })
            };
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
        self.append_readback_copy_at(
            encoder,
            texture,
            wgpu::Origin3d::ZERO,
            extent,
            layout,
            ticket,
        )
    }

    fn append_readback_copy_at(
        &self,
        encoder: &mut WgpuEncoder,
        texture: TextureId,
        origin: wgpu::Origin3d,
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
                origin,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo { buffer, layout },
            extent,
        );
        Ok(())
    }

    pub(crate) fn append_rgba32_float_readback(
        &mut self,
        encoder: &mut WgpuEncoder,
        conversion: &TensorConversionExecution,
    ) -> Result<ReadbackTicket, WgpuBackendError> {
        if conversion.texture_desc.format != PixelFormat::Rgba32Float {
            return Err(WgpuBackendError::UnsupportedTensorConversion {
                label: conversion.label.clone(),
                kind: conversion.kind,
                reason: "WgpuHostTensorBridge currently supports only RGBA32F textures",
            });
        }
        let width = conversion.texture_desc.extent.width;
        let height = conversion.texture_desc.extent.height;
        let (ticket, layout) =
            self.prepare_readback_for_slot(encoder.slot_id, conversion.texture, width, height, 1)?;
        self.append_readback_copy(
            encoder,
            conversion.texture,
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            layout,
            &ticket,
        )?;
        Ok(ticket)
    }

    pub(crate) fn append_rgba32_float_upload(
        &mut self,
        encoder: &mut WgpuEncoder,
        conversion: &TensorConversionExecution,
        bytes: &[u8],
    ) -> Result<(), WgpuBackendError> {
        if conversion.texture_desc.format != PixelFormat::Rgba32Float {
            return Err(WgpuBackendError::UnsupportedTensorConversion {
                label: conversion.label.clone(),
                kind: conversion.kind,
                reason: "WgpuHostTensorBridge currently supports only RGBA32F textures",
            });
        }
        let expected = conversion
            .tensor_desc
            .byte_len()
            .map_err(WgpuBackendError::InvalidHostTensorDescriptor)?;
        if bytes.len() != expected {
            return Err(WgpuBackendError::HostTensorByteLength {
                expected,
                actual: bytes.len(),
            });
        }
        if self.ensure_graph_texture(
            encoder.slot_id,
            conversion.texture,
            conversion.texture_desc,
        )? {
            encoder.allocation_resource_handle_reuse += 1;
        }
        let width = conversion.texture_desc.extent.width;
        let height = conversion.texture_desc.extent.height;
        let bytes_per_row = width
            .checked_mul(PixelFormat::Rgba32Float.bytes_per_texel() as u32)
            .ok_or(WgpuBackendError::ReadbackTooLarge {
                texture: conversion.texture,
            })?;
        let padded_bytes_per_row = bytes_per_row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer_size = padded_bytes_per_row as usize * height as usize;
        let mut padded = vec![0_u8; buffer_size];
        for row in 0..height as usize {
            let source_start = row * bytes_per_row as usize;
            let target_start = row * padded_bytes_per_row as usize;
            padded[target_start..target_start + bytes_per_row as usize]
                .copy_from_slice(&bytes[source_start..source_start + bytes_per_row as usize]);
        }
        let buffer = self
            .context
            .device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("motionforge.host-tensor.upload"),
                size: buffer_size as u64,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        self.context.queue().write_buffer(&buffer, 0, &padded);
        encoder.upload_buffers.push(buffer);
        let buffer = encoder
            .upload_buffers
            .last()
            .expect("upload buffer was inserted");
        let target = self
            .frames
            .get(&encoder.slot_id)
            .and_then(|resources| resources.textures.get(&conversion.texture))
            .ok_or(WgpuBackendError::UnknownTexture {
                texture: conversion.texture,
            })?;
        let command = encoder
            .command
            .as_mut()
            .ok_or(WgpuBackendError::NoActiveFrame)?;
        command.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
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
        if self.admit_idle_pool_resource(ticket.buffer_size) {
            self.readback_pool
                .entry(ticket.buffer_size)
                .or_default()
                .push(buffer);
        }
        if !ticket.lease_released {
            ticket.readback_leases.fetch_sub(1, Ordering::AcqRel);
            ticket.lease_released = true;
        }
        Ok(true)
    }

    fn ensure_pipeline(
        &mut self,
        shader: &fluxen_gpu::ShaderId,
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
            .ok_or_else(|| WgpuBackendError::UnknownShader(shader.as_str().to_owned()))?
            .to_owned();
        self.ensure_pipeline_source(
            shader,
            &source,
            dimension,
            input_format,
            output_format,
            extra_dimensions,
        )
    }

    fn ensure_pipeline_source(
        &mut self,
        shader: &fluxen_gpu::ShaderId,
        source: &str,
        dimension: ResourceDimension,
        input_format: PixelFormat,
        output_format: PixelFormat,
        extra_dimensions: &[ResourceDimension],
    ) -> Result<&wgpu::ComputePipeline, WgpuBackendError> {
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
                PixelFormat::Rgba8
                | PixelFormat::Rgba16
                | PixelFormat::R16Float
                | PixelFormat::R32Float => source.to_owned(),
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

    fn create_texture(
        &mut self,
        desc: TextureDesc,
    ) -> Result<(wgpu::Texture, bool), WgpuBackendError> {
        self.validate_texture_descriptor(desc)?;
        if let Some(texture) = self.texture_pool.get_mut(&desc).and_then(Vec::pop) {
            let bytes = u64::try_from(desc.byte_size().expect("validated texture size"))
                .expect("texture size must fit in the host address space");
            self.release_idle_pool_resource(bytes);
            return Ok((texture, true));
        }
        Ok((
            self.context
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
                    usage: wgpu_texture_usages(desc),
                    view_formats: &[],
                }),
            false,
        ))
    }

    fn ensure_graph_texture(
        &mut self,
        slot_id: u64,
        texture_id: TextureId,
        descriptor: TextureDesc,
    ) -> Result<bool, WgpuBackendError> {
        if self
            .frames
            .get(&slot_id)
            .and_then(|resources| resources.textures.get(&texture_id))
            .is_some()
        {
            return Ok(false);
        }
        let (texture, reused) = self.create_texture(descriptor)?;
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let resources = self
            .frames
            .get_mut(&slot_id)
            .ok_or(WgpuBackendError::NoActiveFrame)?;
        resources.textures.insert(texture_id, texture);
        resources.views.insert(texture_id, view);
        resources.texture_descs.insert(texture_id, descriptor);
        Ok(reused)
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
        if !resources.completed
            || resources.runtime_leases != 0
            || resources.readback_leases.load(Ordering::Acquire) != 0
        {
            return;
        }
        let Some(mut resources) = self.frames.remove(&slot_id) else {
            return;
        };
        for (id, texture) in resources.textures.drain() {
            if !resources.persistent_textures.contains(&id)
                && resources.texture_owners.get(&id).copied().unwrap_or(id) == id
                && let Some(desc) = resources.texture_descs.get(&id)
            {
                let bytes = desc.byte_size().and_then(|size| u64::try_from(size).ok());
                if bytes.is_some_and(|bytes| self.admit_idle_pool_resource(bytes)) {
                    self.texture_pool.entry(*desc).or_default().push(texture);
                }
            }
        }
        for (id, buffer) in resources.buffers.drain() {
            if let Some(desc) = resources.buffer_descs.get(&id) {
                self.recycle_graph_buffer(*desc, buffer);
            }
        }
        for (size, buffer) in resources.parameter_buffers.drain(..) {
            self.recycle_parameter_buffer(size, buffer);
        }
        resources.views.clear();
        resources.texture_descs.clear();
        resources.texture_owners.clear();
        resources.transient_texture_aliases.clear();
        resources.pinned_readback_textures.clear();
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

    fn tile_shader_source(&self, plan: &RenderPlan, shader: &ShaderId) -> Option<String> {
        match shader.as_str() {
            "motionforge.gaussian.horizontal" => Some(GAUSSIAN_HORIZONTAL_TILED_WGSL.to_owned()),
            "motionforge.gaussian.vertical" => Some(GAUSSIAN_VERTICAL_TILED_WGSL.to_owned()),
            _ => self
                .shader_sources
                .get(shader.as_str())
                .cloned()
                .or_else(|| plan.shader_source(shader).map(str::to_owned)),
        }
    }

    fn tile_uniform(
        window: TileWindow,
        image_extent: fluxen_core::Extent,
        compatibility: TilePassCompatibility,
        border_policy: BorderPolicy,
        shader: &ShaderId,
        parameters: &[u8],
    ) -> Result<Vec<u8>, &'static str> {
        if !matches!(border_policy, BorderPolicy::Clamp) {
            return Err("the native tile ABI currently supports only clamp borders");
        }
        let mut uniform = vec![
            0_u8;
            match compatibility {
                TilePassCompatibility::Pointwise { .. } => 48,
                TilePassCompatibility::HaloAware { .. } => 304,
            }
        ];
        fn write_u32(uniform: &mut [u8], offset: usize, value: u32) {
            uniform[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
        }
        write_u32(&mut uniform, 0, window.core.x);
        write_u32(&mut uniform, 4, window.core.y);
        write_u32(&mut uniform, 8, window.core.width);
        write_u32(&mut uniform, 12, window.core.height);
        write_u32(&mut uniform, 16, window.source.x);
        write_u32(&mut uniform, 20, window.source.y);
        write_u32(&mut uniform, 24, window.source.width);
        write_u32(&mut uniform, 28, window.source.height);
        write_u32(&mut uniform, 32, image_extent.width);
        write_u32(&mut uniform, 36, image_extent.height);
        write_u32(&mut uniform, 40, 0);
        write_u32(&mut uniform, 44, 0);
        if matches!(compatibility, TilePassCompatibility::HaloAware { .. }) {
            if !matches!(
                shader.as_str(),
                "motionforge.gaussian.horizontal" | "motionforge.gaussian.vertical"
            ) || parameters.len() < 272
            {
                return Err("the halo tile ABI is currently reserved for Gaussian shaders");
            }
            uniform[48..304].copy_from_slice(&parameters[16..272]);
            let TilePassCompatibility::HaloAware { halo, .. } = compatibility else {
                unreachable!("halo compatibility checked above")
            };
            write_u32(&mut uniform, 40, halo);
        }
        Ok(uniform)
    }

    fn validate_plan_dispatch_limits(&self, plan: &RenderPlan) -> Result<(), WgpuBackendError> {
        let maximum = self
            .context
            .device()
            .limits()
            .max_compute_workgroups_per_dimension;
        for step in plan.steps() {
            let PlanStep::Pass { pass, .. } = step else {
                continue;
            };
            let (label, workgroups) = match pass {
                Pass::Compute(pass) => (&pass.label, pass.workgroups),
                Pass::MixedCompute(pass) => (&pass.label, pass.workgroups),
                Pass::BufferCompute(pass) => (&pass.label, pass.workgroups),
                Pass::IndirectBufferCompute(_) => continue,
                Pass::Upload { .. }
                | Pass::CopyTexture { .. }
                | Pass::BufferUpload { .. }
                | Pass::ExternalInference(_) => {
                    continue;
                }
            };
            for (axis, requested) in workgroups.into_iter().enumerate() {
                if requested > maximum {
                    return Err(WgpuBackendError::WorkgroupsTooLarge {
                        label: label.clone(),
                        axis,
                        requested,
                        maximum,
                    });
                }
            }
        }
        Ok(())
    }

    fn validate_plan_resource_limits(&self, plan: &RenderPlan) -> Result<(), WgpuBackendError> {
        for resource in plan.textures() {
            self.validate_texture_descriptor(resource.desc)?;
        }

        let limits = self.context.device().limits();
        let maximum_storage_buffers = limits.max_storage_buffers_per_shader_stage;
        let maximum_buffer_size = limits.max_storage_buffer_binding_size;
        for resource in plan.buffers() {
            resource
                .desc
                .validate()
                .map_err(WgpuBackendError::InvalidBufferDescriptor)?;
            if !resource.desc.usage.contains(BufferUsage::STORAGE)
                && !resource.desc.usage.contains(BufferUsage::INDIRECT)
            {
                return Err(WgpuBackendError::StorageBufferUsage {
                    required: "STORAGE or INDIRECT",
                });
            }
            if resource.desc.usage.contains(BufferUsage::STORAGE)
                && resource.desc.size > maximum_buffer_size
            {
                return Err(WgpuBackendError::StorageBufferTooLarge {
                    size: resource.desc.size,
                    maximum: maximum_buffer_size,
                });
            }
        }

        for step in plan.steps() {
            let PlanStep::Pass { pass, .. } = step else {
                continue;
            };
            let (label, binding_count) = match pass {
                Pass::MixedCompute(pass) => (&pass.label, pass.buffer_bindings.len()),
                Pass::BufferCompute(pass) => (&pass.label, pass.bindings.len()),
                Pass::IndirectBufferCompute(pass) => (&pass.label, pass.bindings.len()),
                Pass::Compute(_)
                | Pass::CopyTexture { .. }
                | Pass::Upload { .. }
                | Pass::BufferUpload { .. }
                | Pass::ExternalInference(_) => continue,
            };
            if binding_count > maximum_storage_buffers as usize {
                return Err(WgpuBackendError::StorageBindingsTooLarge {
                    label: label.clone(),
                    requested: binding_count,
                    maximum: maximum_storage_buffers,
                });
            }
        }
        Ok(())
    }

    fn validate_texture_descriptor(&self, desc: TextureDesc) -> Result<(), WgpuBackendError> {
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

        let format_features = self
            .context
            .adapter()
            .get_texture_format_features(wgpu_texture_format(desc.format));
        let required_usages = wgpu_texture_usages(desc);
        if !format_features.allowed_usages.contains(required_usages) {
            return Err(WgpuBackendError::UnsupportedTexture {
                dimension: desc.dimension,
                format: desc.format,
            });
        }

        let limits = self.context.device().limits();
        let maximum = match desc.dimension {
            ResourceDimension::D2 => Extent::new_2d(
                limits.max_texture_dimension_2d,
                limits.max_texture_dimension_2d,
            ),
            ResourceDimension::D3 => Extent::new_3d(
                limits.max_texture_dimension_3d,
                limits.max_texture_dimension_3d,
                limits.max_texture_dimension_3d,
            ),
            ResourceDimension::D1 => unreachable!("one-dimensional textures rejected above"),
        };
        let exceeds_device_limit = match desc.dimension {
            ResourceDimension::D2 => {
                desc.extent.width > maximum.width || desc.extent.height > maximum.height
            }
            ResourceDimension::D3 => {
                desc.extent.width > maximum.width
                    || desc.extent.height > maximum.height
                    || desc.extent.depth > maximum.depth
            }
            ResourceDimension::D1 => unreachable!("one-dimensional textures rejected above"),
        };
        if exceeds_device_limit {
            return Err(WgpuBackendError::TextureTooLarge {
                dimension: desc.dimension,
                requested: desc.extent,
                maximum,
            });
        }
        Ok(())
    }

    fn take_parameter_buffer(&mut self, size: usize, label: &'static str) -> wgpu::Buffer {
        if let Some(buffer) = self.parameter_pool.get_mut(&size).and_then(Vec::pop) {
            self.release_idle_pool_resource(size as u64);
            return buffer;
        }
        self.context
            .device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
    }

    fn recycle_parameter_buffer(&mut self, size: usize, buffer: wgpu::Buffer) {
        if self.admit_idle_pool_resource(size as u64) {
            self.parameter_pool.entry(size).or_default().push(buffer);
        }
    }
}

impl Backend for WgpuBackend {
    type Error = WgpuBackendError;
    type Encoder = WgpuEncoder;
    type Submission = WgpuSubmission;

    fn capabilities(&self) -> fluxen_gpu::BackendCapabilities {
        const DIMENSIONS: &[ResourceDimension] = &[ResourceDimension::D2, ResourceDimension::D3];
        const FORMATS: &[PixelFormat] = &[
            PixelFormat::Rgba8,
            PixelFormat::Rgba16,
            PixelFormat::Rgba16Float,
            PixelFormat::Rgba32Float,
            PixelFormat::R16Float,
            PixelFormat::R32Float,
        ];
        fluxen_gpu::BackendCapabilities {
            dimensions: DIMENSIONS,
            formats: FORMATS,
            max_additional_sampled_resources: 4,
            supports_native_shaders: false,
        }
    }

    fn allocation_capabilities(&self) -> AllocationCapabilities {
        AllocationCapabilities::resource_handles_only()
    }

    fn allocation_report(&self) -> AllocationReport {
        self.last_allocation_report.clone()
    }

    fn begin_frame(&mut self, frame: &FrameDesc) -> Result<Self::Encoder, Self::Error> {
        frame.validate().map_err(WgpuBackendError::InvalidFrame)?;
        self.poll_abandoned_submissions();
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
            texture_owners: HashMap::new(),
            transient_texture_aliases: HashSet::new(),
            pinned_readback_textures: HashSet::new(),
            persistent_textures: std::collections::HashSet::new(),
            parameter_buffers: Vec::new(),
            readback_leases: Arc::new(AtomicUsize::new(0)),
            completed: false,
            runtime_leases: 0,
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
            upload_buffers: Vec::new(),
            allocation_logical_slot_reuse: 0,
            allocation_resource_handle_reuse: 0,
            tracks_graph_allocations: true,
            pinned_readback_textures: HashSet::new(),
            allow_transient_texture_aliasing: false,
            skip_runtime_repeat_regions: false,
            preserve_existing_buffers: false,
            pass_filter: None,
            step_filter: None,
            retains_runtime_slot: false,
            parameter_snapshot: None,
        })
    }

    fn execute_plan(
        &mut self,
        plan: &RenderPlan,
        encoder: &mut Self::Encoder,
    ) -> Result<(), Self::Error> {
        self.validate_plan_dispatch_limits(plan)?;
        self.validate_plan_resource_limits(plan)?;
        let slot_id = encoder.slot_id;
        if !self.frames.contains_key(&slot_id) {
            return Err(WgpuBackendError::NoActiveFrame);
        }
        let mut resource_handle_reuse = 0;
        let allocation_plan = plan.allocation_plan();
        let mut aliased_textures = HashMap::<AllocationSlotId, wgpu::Texture>::new();
        let mut slot_owners = HashMap::<AllocationSlotId, TextureId>::new();
        let mut slot_members = HashMap::<AllocationSlotId, Vec<TextureId>>::new();
        for resource in plan.textures() {
            let persistent = plan.is_history_texture(resource.id);
            let existing = self
                .frames
                .get(&slot_id)
                .and_then(|resources| resources.textures.get(&resource.id))
                .cloned();
            let existing_owner = self
                .frames
                .get(&slot_id)
                .and_then(|resources| resources.texture_owners.get(&resource.id))
                .copied()
                .unwrap_or(resource.id);
            let reusable_slot = if encoder.allow_transient_texture_aliasing
                && !persistent
                && !resource.external
                && !encoder.pinned_readback_textures.contains(&resource.id)
            {
                allocation_plan
                    .resource(resource.id)
                    .and_then(|allocation| allocation.slot)
            } else {
                None
            };
            if let Some(slot) = reusable_slot {
                slot_members.entry(slot).or_default().push(resource.id);
            }
            let (texture, reused, owner) = if let Some(texture) = existing {
                let owner = reusable_slot
                    .and_then(|slot| slot_owners.get(&slot).copied())
                    .unwrap_or(existing_owner);
                if let Some(slot) = reusable_slot {
                    aliased_textures
                        .entry(slot)
                        .or_insert_with(|| texture.clone());
                    slot_owners.entry(slot).or_insert(owner);
                }
                (texture, false, owner)
            } else if persistent {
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
                let texture = match history.latest_slot {
                    Some(slot) => history.textures[slot].clone(),
                    None => self
                        .pending_history_seed
                        .as_ref()
                        .filter(|seed| seed.history_texture == resource.id)
                        .map(|seed| seed.destination.clone())
                        .ok_or(WgpuBackendError::HistoryEmpty)?,
                };
                (texture, false, resource.id)
            } else if encoder.pinned_readback_textures.contains(&resource.id) {
                let (texture, reused) = self.create_texture(resource.desc)?;
                (texture, reused, resource.id)
            } else if let Some(slot) = reusable_slot
                && let Some(texture) = aliased_textures.get(&slot)
            {
                resource_handle_reuse += 1;
                let owner = *slot_owners
                    .get(&slot)
                    .expect("aliased slot has a logical owner");
                (texture.clone(), true, owner)
            } else {
                let (texture, reused) = self.create_texture(resource.desc)?;
                if let Some(slot) = reusable_slot {
                    aliased_textures.insert(slot, texture.clone());
                    slot_owners.insert(slot, resource.id);
                }
                (texture, reused, resource.id)
            };
            resource_handle_reuse += usize::from(reused);
            let resources = self
                .frames
                .get_mut(&slot_id)
                .expect("frame slot validated before resource allocation");
            resources.textures.insert(resource.id, texture);
            resources.texture_owners.insert(resource.id, owner);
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

        if encoder.allow_transient_texture_aliasing {
            let resources = self
                .frames
                .get_mut(&slot_id)
                .expect("frame slot validated before resource allocation");
            for members in slot_members.values().filter(|members| members.len() > 1) {
                resources
                    .transient_texture_aliases
                    .extend(members.iter().copied());
            }
        }

        for resource in plan.buffers() {
            if encoder.preserve_existing_buffers
                && self.frames.get(&slot_id).is_some_and(|resources| {
                    resources.buffers.contains_key(&resource.id)
                        && resources.buffer_descs.get(&resource.id) == Some(&resource.desc)
                })
            {
                continue;
            }
            let (buffer, reused) = self.create_graph_buffer(resource.desc)?;
            resource_handle_reuse += usize::from(reused);
            let resources = self
                .frames
                .get_mut(&slot_id)
                .expect("frame slot validated before buffer allocation");
            resources.buffers.insert(resource.id, buffer);
            resources.buffer_descs.insert(resource.id, resource.desc);
        }

        for (step_index, step) in plan.steps().enumerate() {
            if encoder
                .step_filter
                .is_some_and(|(start, end)| step_index < start || step_index >= end)
            {
                continue;
            }
            match step {
                PlanStep::TensorConversion { .. } if encoder.pass_filter.is_some() => continue,
                PlanStep::TensorConversion { conversion, .. } => {
                    let operation = plan
                        .tensor_conversion_execution(conversion)
                        .map_err(WgpuBackendError::InvalidTensorConversion)?;
                    self.execute_tensor_conversion(&operation, encoder)?;
                }
                PlanStep::Pass {
                    id: _,
                    pass_id,
                    pass,
                } => {
                    if encoder
                        .pass_filter
                        .as_ref()
                        .is_some_and(|filter| !filter.contains(&pass_id))
                        || (encoder.skip_runtime_repeat_regions
                            && plan
                                .runtime_repeat_regions()
                                .iter()
                                .any(|region| region.passes.contains(&pass_id)))
                    {
                        continue;
                    }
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
                            if let Some(seed) = self
                                .pending_history_seed
                                .as_ref()
                                .filter(|seed| seed.source == *texture)
                            {
                                let desc = plan_texture(plan, *texture)?.desc;
                                let history_desc = plan_texture(plan, seed.history_texture)?.desc;
                                if !desc.has_same_layout(history_desc) {
                                    return Err(WgpuBackendError::HistoryDescriptorMismatch {
                                        expected: history_desc,
                                        actual: desc,
                                    });
                                }
                                let source = self
                                    .frames
                                    .get(&slot_id)
                                    .and_then(|resources| resources.textures.get(texture))
                                    .ok_or(WgpuBackendError::UnknownTexture {
                                        texture: *texture,
                                    })?;
                                let command = encoder
                                    .command
                                    .as_mut()
                                    .ok_or(WgpuBackendError::NoActiveFrame)?;
                                command.copy_texture_to_texture(
                                    wgpu::TexelCopyTextureInfo {
                                        texture: source,
                                        mip_level: 0,
                                        origin: wgpu::Origin3d::ZERO,
                                        aspect: wgpu::TextureAspect::All,
                                    },
                                    wgpu::TexelCopyTextureInfo {
                                        texture: &seed.destination,
                                        mip_level: 0,
                                        origin: wgpu::Origin3d::ZERO,
                                        aspect: wgpu::TextureAspect::All,
                                    },
                                    wgpu::Extent3d {
                                        width: desc.extent.width,
                                        height: desc.extent.height,
                                        depth_or_array_layers: desc.extent.depth,
                                    },
                                );
                            }
                        }
                        Pass::CopyTexture {
                            source,
                            destination,
                        } => {
                            let source_id = *source;
                            let source_texture = self
                                .frames
                                .get(&slot_id)
                                .and_then(|resources| resources.textures.get(source))
                                .ok_or(WgpuBackendError::UnknownTexture { texture: *source })?;
                            let destination_texture = self
                                .frames
                                .get(&slot_id)
                                .and_then(|resources| resources.textures.get(destination))
                                .ok_or(WgpuBackendError::UnknownTexture {
                                    texture: *destination,
                                })?;
                            let desc = plan_texture(plan, source_id)?.desc;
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
                                    texture: destination_texture,
                                    mip_level: 0,
                                    origin: wgpu::Origin3d::ZERO,
                                    aspect: wgpu::TextureAspect::All,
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
                            let input_sample_type = wgpu_sample_type(input_desc.format);
                            if extra_descriptors.iter().any(|resource| {
                                wgpu_sample_type(resource.desc.format) != input_sample_type
                            }) {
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
                                        && extra_dimensions.iter().all(|dimension| {
                                            *dimension == ResourceDimension::D2
                                        }) =>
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
                            let patched_parameters = encoder
                                .parameter_snapshot
                                .as_ref()
                                .map(|snapshot| {
                                    plan.resolve_parameter_bytes_for_pass(pass_id, snapshot)
                                })
                                .transpose()
                                .map_err(WgpuBackendError::GraphParameter)?
                                .flatten();
                            let parameter_bytes =
                                patched_parameters.as_deref().unwrap_or(&compute.parameters);
                            let parameter_size = aligned_uniform_size(parameter_bytes.len());
                            let parameters = self.take_parameter_buffer(
                                parameter_size,
                                "motionforge.plan.parameters",
                            );
                            self.context
                                .queue()
                                .write_buffer(&parameters, 0, parameter_bytes);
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
                            binding_entries.extend(extra_views.iter().enumerate().map(
                                |(index, view)| wgpu::BindGroupEntry {
                                    binding: 3 + index as u32,
                                    resource: wgpu::BindingResource::TextureView(view),
                                },
                            ));
                            let bindings = self.context.device().create_bind_group(
                                &wgpu::BindGroupDescriptor {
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
                                },
                            );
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
                                .or_else(|| {
                                    self.shader_sources.get(compute.shader.as_str()).cloned()
                                })
                                .ok_or_else(|| {
                                    WgpuBackendError::UnknownShader(
                                        compute.shader.as_str().to_owned(),
                                    )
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
                                .or_else(|| {
                                    self.shader_sources.get(compute.shader.as_str()).cloned()
                                });
                            self.encode_graph_buffer_compute(
                                encoder,
                                compute,
                                source.as_deref(),
                                &buffers,
                            )?;
                        }
                        Pass::IndirectBufferCompute(compute) => {
                            let buffers = self
                                .frames
                                .get(&slot_id)
                                .ok_or(WgpuBackendError::NoActiveFrame)?
                                .buffers
                                .clone();
                            let source = plan
                                .shader_source(&compute.shader)
                                .map(str::to_owned)
                                .or_else(|| {
                                    self.shader_sources.get(compute.shader.as_str()).cloned()
                                });
                            self.encode_graph_indirect_buffer_compute(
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
            }
        }
        encoder.allocation_logical_slot_reuse = plan.allocation_plan().logical_reuse_count();
        encoder.allocation_resource_handle_reuse += resource_handle_reuse;
        Ok(())
    }

    fn execute_tensor_conversion(
        &mut self,
        conversion: &TensorConversionExecution,
        _encoder: &mut Self::Encoder,
    ) -> Result<(), Self::Error> {
        Err(WgpuBackendError::UnsupportedTensorConversion {
            label: conversion.label.clone(),
            kind: conversion.kind,
            reason: "host-staged readback and upload are owned by the Slice 3 bridge",
        })
    }

    fn execute_tile_plan(
        &mut self,
        plan: &RenderPlan,
        tile_plan: &TileExecutionPlan,
        encoder: &mut Self::Encoder,
    ) -> Result<(), Self::Error> {
        let slot_id = encoder.slot_id;
        if !self.frames.contains_key(&slot_id) {
            return Err(WgpuBackendError::NoActiveFrame);
        }
        if !plan.history_textures().is_empty() {
            return Err(WgpuBackendError::UnsupportedTileExecution {
                pass_index: usize::MAX,
                label: "tile plan".into(),
                reason: "native tiles do not yet support persistent history bindings",
            });
        }
        if plan
            .steps()
            .any(|step| matches!(step, PlanStep::TensorConversion { .. }))
        {
            return Err(WgpuBackendError::UnsupportedTileExecution {
                pass_index: usize::MAX,
                label: "tile plan".into(),
                reason: "native tiles do not yet support tensor conversion steps",
            });
        }

        let mut resource_handle_reuse = 0;
        for resource in plan.textures() {
            if resource.desc.dimension != ResourceDimension::D2
                || resource.desc.format != PixelFormat::Rgba8
            {
                let label = tile_plan
                    .tile_passes()
                    .first()
                    .and_then(|tile_pass| plan.passes().get(tile_pass.pass_index))
                    .and_then(|pass| match pass {
                        Pass::Compute(compute) => Some(compute.label.clone()),
                        _ => None,
                    })
                    .unwrap_or_else(|| "tile plan".into());
                return Err(WgpuBackendError::UnsupportedTileExecution {
                    pass_index: tile_plan
                        .tile_passes()
                        .first()
                        .map_or(usize::MAX, |tile_pass| tile_pass.pass_index),
                    label,
                    reason: "native tiles currently support only D2 Rgba8 textures",
                });
            }
            let (texture, reused) = self.create_texture(resource.desc)?;
            resource_handle_reuse += usize::from(reused);
            let resources = self
                .frames
                .get_mut(&slot_id)
                .ok_or(WgpuBackendError::NoActiveFrame)?;
            resources.textures.insert(resource.id, texture);
            let view = resources
                .textures
                .get(&resource.id)
                .expect("tile texture was inserted")
                .create_view(&wgpu::TextureViewDescriptor::default());
            resources.views.insert(resource.id, view);
            resources.texture_descs.insert(resource.id, resource.desc);
        }
        for resource in plan.buffers() {
            let (buffer, reused) = self.create_graph_buffer(resource.desc)?;
            resource_handle_reuse += usize::from(reused);
            let resources = self
                .frames
                .get_mut(&slot_id)
                .ok_or(WgpuBackendError::NoActiveFrame)?;
            resources.buffers.insert(resource.id, buffer);
            resources.buffer_descs.insert(resource.id, resource.desc);
        }

        for step in plan.steps() {
            let PlanStep::Pass { pass, .. } = step else {
                continue;
            };
            match pass {
                Pass::Upload { texture, data } => {
                    let target = self
                        .frames
                        .get(&slot_id)
                        .and_then(|resources| resources.textures.get(texture))
                        .ok_or(WgpuBackendError::UnknownTexture { texture: *texture })?;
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
                                plan_texture(plan, *texture)?.desc.extent.width * 4,
                            ),
                            rows_per_image: Some(plan_texture(plan, *texture)?.desc.extent.height),
                        },
                        wgpu::Extent3d {
                            width: plan_texture(plan, *texture)?.desc.extent.width,
                            height: plan_texture(plan, *texture)?.desc.extent.height,
                            depth_or_array_layers: 1,
                        },
                    );
                }
                Pass::BufferUpload { buffer, data } => {
                    let target = self
                        .frames
                        .get(&slot_id)
                        .and_then(|resources| resources.buffers.get(buffer))
                        .ok_or(WgpuBackendError::UnknownBuffer { buffer: *buffer })?;
                    self.context.queue().write_buffer(target, 0, data);
                }
                Pass::Compute(_) => {}
                _ => {
                    return Err(WgpuBackendError::UnsupportedTileExecution {
                        pass_index: usize::MAX,
                        label: "tile plan".into(),
                        reason: "tile plans may contain only texture uploads and compute passes",
                    });
                }
            }
        }

        for dispatch in tile_plan.dispatches() {
            let pass = plan.passes().get(dispatch.pass_index()).ok_or(
                WgpuBackendError::UnsupportedTileExecution {
                    pass_index: dispatch.pass_index(),
                    label: "tile plan".into(),
                    reason: "tile dispatch references an unknown pass",
                },
            )?;
            let Pass::Compute(compute) = pass else {
                return Err(WgpuBackendError::UnsupportedTileExecution {
                    pass_index: dispatch.pass_index(),
                    label: "tile plan".into(),
                    reason: "tile dispatch must target a compute pass",
                });
            };
            let input = compute.reads.first().copied().ok_or_else(|| {
                WgpuBackendError::UnsupportedTileExecution {
                    pass_index: dispatch.pass_index(),
                    label: compute.label.clone(),
                    reason: "tile compute pass has no input texture",
                }
            })?;
            let output = compute.writes.first().copied().ok_or_else(|| {
                WgpuBackendError::UnsupportedTileExecution {
                    pass_index: dispatch.pass_index(),
                    label: compute.label.clone(),
                    reason: "tile compute pass has no output texture",
                }
            })?;
            let input_desc = plan_texture(plan, input)?.desc;
            let output_desc = plan_texture(plan, output)?.desc;
            if input_desc.dimension != output_desc.dimension
                || input_desc.format != output_desc.format
                || input_desc.extent != output_desc.extent
                || input_desc.dimension != ResourceDimension::D2
            {
                return Err(WgpuBackendError::UnsupportedTileExecution {
                    pass_index: dispatch.pass_index(),
                    label: compute.label.clone(),
                    reason: "tile input and output descriptors must match as D2 textures",
                });
            }
            let source = self
                .tile_shader_source(plan, &compute.shader)
                .ok_or_else(|| WgpuBackendError::UnsupportedTileExecution {
                    pass_index: dispatch.pass_index(),
                    label: compute.label.clone(),
                    reason: "no tile-coordinate WGSL source is registered for this shader",
                })?;
            let pipeline = self
                .ensure_pipeline_source(
                    &compute.shader,
                    &source,
                    ResourceDimension::D2,
                    PixelFormat::Rgba8,
                    PixelFormat::Rgba8,
                    &[],
                )?
                .clone();
            let uniform = Self::tile_uniform(
                dispatch.window(),
                input_desc.extent,
                dispatch.compatibility(),
                dispatch.border_policy(),
                &compute.shader,
                &compute.parameters,
            )
            .map_err(|reason| WgpuBackendError::UnsupportedTileExecution {
                pass_index: dispatch.pass_index(),
                label: compute.label.clone(),
                reason,
            })?;
            let parameter_size = aligned_uniform_size(uniform.len());
            let parameter_buffer =
                self.take_parameter_buffer(parameter_size, "motionforge.tile.parameters");
            self.context
                .queue()
                .write_buffer(&parameter_buffer, 0, &uniform);
            self.frames
                .get_mut(&slot_id)
                .ok_or(WgpuBackendError::NoActiveFrame)?
                .parameter_buffers
                .push((parameter_size, parameter_buffer));
            let resources = self
                .frames
                .get(&slot_id)
                .ok_or(WgpuBackendError::NoActiveFrame)?;
            let input_view = resources
                .views
                .get(&input)
                .ok_or(WgpuBackendError::UnknownTexture { texture: input })?;
            let output_view = resources
                .views
                .get(&output)
                .ok_or(WgpuBackendError::UnknownTexture { texture: output })?;
            let parameters = &resources
                .parameter_buffers
                .last()
                .expect("tile parameter buffer was retained")
                .1;
            let layout = self
                .bind_group_layouts
                .get(&BindGroupLayoutKey {
                    dimension: ResourceDimension::D2,
                    input_format: PixelFormat::Rgba8,
                    output_format: PixelFormat::Rgba8,
                    extra_dimensions: Vec::new(),
                })
                .ok_or(WgpuBackendError::UnsupportedTexture {
                    dimension: ResourceDimension::D2,
                    format: PixelFormat::Rgba8,
                })?;
            let bindings = self
                .context
                .device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&compute.label),
                    layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(input_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(output_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: parameters.as_entire_binding(),
                        },
                    ],
                });
            let command = encoder
                .command
                .as_mut()
                .ok_or(WgpuBackendError::NoActiveFrame)?;
            let mut compute_pass = command.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(&compute.label),
                timestamp_writes: None,
            });
            compute_pass.set_pipeline(&pipeline);
            compute_pass.set_bind_group(0, &bindings, &[]);
            compute_pass.dispatch_workgroups(
                dispatch.workgroups()[0],
                dispatch.workgroups()[1],
                dispatch.workgroups()[2],
            );
        }
        encoder.allocation_logical_slot_reuse = plan.allocation_plan().logical_reuse_count();
        encoder.allocation_resource_handle_reuse += resource_handle_reuse;
        Ok(())
    }

    fn submit(&mut self, encoder: Self::Encoder) -> Result<Self::Submission, Self::Error> {
        #[cfg(feature = "internal-candidate-tests")]
        if std::mem::take(&mut self.fail_next_submit_for_test) {
            self.abort(encoder);
            return Err(WgpuBackendError::InjectedSubmitFailure);
        }
        let WgpuEncoder {
            slot_id,
            mut command,
            upload_buffers,
            allocation_logical_slot_reuse,
            allocation_resource_handle_reuse,
            tracks_graph_allocations,
            retains_runtime_slot,
            ..
        } = encoder;
        let command = command.take().ok_or(WgpuBackendError::NoActiveFrame)?;
        if retains_runtime_slot {
            self.frames
                .get_mut(&slot_id)
                .ok_or(WgpuBackendError::NoActiveFrame)?
                .runtime_leases += 1;
        }
        self.context.queue().submit([command.finish()]);
        if tracks_graph_allocations {
            self.last_allocation_report = AllocationReport::observed(
                allocation_logical_slot_reuse,
                allocation_resource_handle_reuse,
                ReportValue::Unavailable(ReportUnavailable::Unsupported),
                AllocationCapabilities::resource_handles_only(),
            );
        }
        let (sender, receiver) = std::sync::mpsc::channel();
        self.context.queue().on_submitted_work_done(move || {
            let _ = sender.send(());
        });
        Ok(WgpuSubmission {
            receiver,
            slot_id,
            upload_buffers,
        })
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
                submission.upload_buffers.clear();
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
            let buffer = self.take_parameter_buffer(size, "motionforge.mixed.parameters");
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
