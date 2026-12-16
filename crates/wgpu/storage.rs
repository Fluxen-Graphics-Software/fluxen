use crate::{WgpuBackend, WgpuBackendError, WgpuEncoder, WgpuSubmission};
use motionforge_algorithms::{GpuWatershedConfig, GpuWatershedReport};
use motionforge_core::{BufferDesc, BufferUsage};
use motionforge_gpu::{Access, Backend, BufferComputePass, BufferId, IndirectBufferComputePass};
use std::{collections::HashMap, ops::Range, sync::mpsc};

/// Usage flags for a backend-owned storage buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StorageBufferUsage(u32);

impl StorageBufferUsage {
    /// The buffer can be bound as a storage resource.
    pub const STORAGE: Self = Self(1 << 0);
    /// The buffer can be the source of a GPU copy.
    pub const COPY_SRC: Self = Self(1 << 1);
    /// The buffer can be the destination of a host upload.
    pub const COPY_DST: Self = Self(1 << 2);

    /// Combines two usage flags.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns whether all flags in `required` are present.
    pub const fn contains(self, required: Self) -> bool {
        self.0 & required.0 == required.0
    }

    fn to_wgpu(self) -> wgpu::BufferUsages {
        let mut usage = wgpu::BufferUsages::empty();
        if self.contains(Self::STORAGE) {
            usage |= wgpu::BufferUsages::STORAGE;
        }
        if self.contains(Self::COPY_SRC) {
            usage |= wgpu::BufferUsages::COPY_SRC;
        }
        if self.contains(Self::COPY_DST) {
            usage |= wgpu::BufferUsages::COPY_DST;
        }
        usage
    }
}

/// Allocation contract for a storage buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StorageBufferDescriptor {
    /// Allocation size in bytes.
    pub size: u64,
    /// Requested GPU usages.
    pub usage: StorageBufferUsage,
}

impl StorageBufferDescriptor {
    /// Creates a storage-only descriptor.
    pub const fn storage(size: u64) -> Self {
        Self {
            size,
            usage: StorageBufferUsage::STORAGE,
        }
    }

    /// Creates a descriptor suitable for upload and storage binding.
    pub const fn storage_with_copy_dst(size: u64) -> Self {
        Self {
            size,
            usage: StorageBufferUsage::STORAGE.union(StorageBufferUsage::COPY_DST),
        }
    }

    /// Creates a descriptor suitable for storage binding and readback copies.
    pub const fn storage_with_copy_src(size: u64) -> Self {
        Self {
            size,
            usage: StorageBufferUsage::STORAGE.union(StorageBufferUsage::COPY_SRC),
        }
    }
}

/// A backend-owned storage buffer. It is valid only with the backend that created it.
pub struct StorageBuffer {
    buffer: wgpu::Buffer,
    descriptor: StorageBufferDescriptor,
}

impl StorageBuffer {
    /// Returns the descriptor used for allocation.
    pub const fn descriptor(&self) -> StorageBufferDescriptor {
        self.descriptor
    }

    /// Returns the allocated byte length.
    pub const fn size(&self) -> u64 {
        self.descriptor.size
    }
}

/// Access mode for one storage binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StorageBufferAccess {
    /// The shader may only read the binding.
    ReadOnly,
    /// The shader may read and write the binding.
    ReadWrite,
}

/// A storage buffer binding for [`StorageComputePass`].
pub struct StorageBufferBinding<'a> {
    buffer: &'a StorageBuffer,
    access: StorageBufferAccess,
}

impl<'a> StorageBufferBinding<'a> {
    /// Binds a storage buffer as read-only.
    pub const fn read_only(buffer: &'a StorageBuffer) -> Self {
        Self {
            buffer,
            access: StorageBufferAccess::ReadOnly,
        }
    }

    /// Binds a storage buffer as read-write.
    pub const fn read_write(buffer: &'a StorageBuffer) -> Self {
        Self {
            buffer,
            access: StorageBufferAccess::ReadWrite,
        }
    }
}

/// A standalone storage-buffer compute dispatch.
pub struct StorageComputePass<'a> {
    /// Human-readable label used in wgpu diagnostics.
    pub label: String,
    /// WGSL source containing `main` and matching storage bindings.
    pub shader: String,
    bindings: Vec<StorageBufferBinding<'a>>,
    /// Number of workgroups to dispatch.
    pub workgroups: [u32; 3],
    indirect: Option<(&'a wgpu::Buffer, u64)>,
}

impl<'a> StorageComputePass<'a> {
    /// Creates a dispatch with bindings numbered from zero in declaration order.
    pub fn new(
        label: impl Into<String>,
        shader: impl Into<String>,
        bindings: impl IntoIterator<Item = StorageBufferBinding<'a>>,
        workgroups: [u32; 3],
    ) -> Result<Self, WgpuBackendError> {
        if workgroups.contains(&0) {
            return Err(WgpuBackendError::InvalidStorageWorkgroups);
        }
        let bindings = bindings.into_iter().collect::<Vec<_>>();
        if bindings.is_empty() {
            return Err(WgpuBackendError::EmptyStorageBindings);
        }
        Ok(Self {
            label: label.into(),
            shader: shader.into(),
            bindings,
            workgroups,
            indirect: None,
        })
    }

    fn new_indirect(
        label: impl Into<String>,
        shader: impl Into<String>,
        bindings: impl IntoIterator<Item = StorageBufferBinding<'a>>,
        indirect: &'a wgpu::Buffer,
        offset: u64,
    ) -> Result<Self, WgpuBackendError> {
        if !offset.is_multiple_of(4)
            || offset
                .checked_add(12)
                .is_none_or(|end| end > indirect.size())
        {
            return Err(WgpuBackendError::InvalidIndirectDispatch);
        }
        let bindings = bindings.into_iter().collect::<Vec<_>>();
        if bindings.is_empty() {
            return Err(WgpuBackendError::EmptyStorageBindings);
        }
        Ok(Self {
            label: label.into(),
            shader: shader.into(),
            bindings,
            workgroups: [0; 3],
            indirect: Some((indirect, offset)),
        })
    }
}

/// Completed bytes returned by an asynchronous storage-buffer readback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferReadback {
    bytes: Vec<u8>,
    offset: u64,
}

impl BufferReadback {
    pub(crate) fn new(bytes: Vec<u8>, offset: u64) -> Self {
        Self { bytes, offset }
    }

    /// Returns the copied bytes without decoding them.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the host allocation capacity retained by this readback.
    pub fn capacity_bytes(&self) -> usize {
        self.bytes.capacity()
    }

    /// Consumes the readback and returns its packed bytes without copying.
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    /// Returns the source-buffer byte offset represented by this result.
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    /// Decodes native-endian `u32` values after validating the byte length.
    pub fn into_u32s(self) -> Result<Vec<u32>, WgpuBackendError> {
        if !self.bytes.len().is_multiple_of(std::mem::size_of::<u32>()) {
            return Err(WgpuBackendError::ReadbackType {
                type_name: "u32",
                byte_length: self.bytes.len(),
            });
        }
        Ok(self
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| u32::from_ne_bytes(*bytes))
            .collect())
    }

    /// Decodes native-endian `f32` values after validating the byte length.
    pub fn into_f32s(self) -> Result<Vec<f32>, WgpuBackendError> {
        if !self.bytes.len().is_multiple_of(std::mem::size_of::<f32>()) {
            return Err(WgpuBackendError::ReadbackType {
                type_name: "f32",
                byte_length: self.bytes.len(),
            });
        }
        Ok(self
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_ne_bytes(*bytes))
            .collect())
    }
}

/// An in-flight asynchronous storage-buffer readback.
pub struct BufferReadbackTicket {
    buffer: Option<wgpu::Buffer>,
    map_sender: Option<mpsc::Sender<Result<(), wgpu::BufferAsyncError>>>,
    receiver: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    buffer_size: u64,
    offset: u64,
    size: u64,
}

impl BufferReadbackTicket {
    /// Returns the exact descriptor-sized GPU staging allocation owned by this ticket.
    pub const fn staging_buffer_size_bytes(&self) -> u64 {
        if self.buffer.is_some() {
            self.buffer_size
        } else {
            0
        }
    }
}

struct StorageBufferPool {
    buffers: HashMap<StorageBufferDescriptor, Vec<wgpu::Buffer>>,
}

impl StorageBufferPool {
    fn new() -> Self {
        Self {
            buffers: HashMap::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct StoragePipelineKey {
    shader_hash: u64,
    accesses: Vec<StorageBufferAccess>,
}

pub(crate) struct StorageRuntime {
    pool: StorageBufferPool,
    graph_buffers: HashMap<BufferDesc, Vec<wgpu::Buffer>>,
    readback_pool: HashMap<u64, Vec<wgpu::Buffer>>,
    pipelines: HashMap<StoragePipelineKey, wgpu::ComputePipeline>,
    layouts: HashMap<Vec<StorageBufferAccess>, wgpu::BindGroupLayout>,
}

impl StorageRuntime {
    pub(crate) fn new() -> Self {
        Self {
            pool: StorageBufferPool::new(),
            graph_buffers: HashMap::new(),
            readback_pool: HashMap::new(),
            pipelines: HashMap::new(),
            layouts: HashMap::new(),
        }
    }

    pub(crate) fn clear_idle_pools(&mut self) {
        self.pool.buffers.clear();
        self.graph_buffers.clear();
        self.readback_pool.clear();
    }
}

impl WgpuBackend {
    /// Executes bounded GPU watershed propagation and probes one additional round for stability.
    ///
    /// The configured rounds remain the work budget. The probe is a readback-backed validation
    /// round used only to report convergence; it does not silently extend the reported budget.
    pub fn execute_watershed_with_report(
        &mut self,
        labels: &StorageBuffer,
        foreground: &StorageBuffer,
        dimensions: &StorageBuffer,
        config: GpuWatershedConfig,
    ) -> Result<GpuWatershedReport, WgpuBackendError> {
        let pass = || {
            StorageComputePass::new(
                "gpu watershed",
                config.shader_source(),
                [
                    StorageBufferBinding::read_write(labels),
                    StorageBufferBinding::read_only(foreground),
                    StorageBufferBinding::read_only(dimensions),
                ],
                config.workgroups(),
            )
        };
        let mut first = self.execute_storage_compute_iterations_with_readback(
            &pass()?,
            labels,
            0..labels.size(),
            config.max_iterations,
        )?;
        let labels_after_budget = loop {
            if let Some(readback) = self.poll_buffer_readback(&mut first.1)? {
                break readback.into_u32s()?;
            }
            std::thread::yield_now();
        };
        let _ = self.poll_submission(&mut first.0)?;

        let mut probe = self.execute_storage_compute_iterations_with_readback(
            &pass()?,
            labels,
            0..labels.size(),
            1,
        )?;
        let labels_after_probe = loop {
            if let Some(readback) = self.poll_buffer_readback(&mut probe.1)? {
                break readback.into_u32s()?;
            }
            std::thread::yield_now();
        };
        let _ = self.poll_submission(&mut probe.0)?;
        let converged = labels_after_budget == labels_after_probe;
        let unlabeled = labels_after_budget
            .iter()
            .filter(|label| **label == u32::MAX)
            .count();
        Ok(GpuWatershedReport {
            labels: labels_after_budget,
            iterations: config.max_iterations,
            converged,
            unlabeled,
        })
    }

    /// Computes an exact 256-bin Rec. 709 brightness histogram for packed RGBA8 pixels on the GPU.
    ///
    /// Pixels are supplied as tightly packed RGBA bytes. The method uploads them once, performs
    /// atomic accumulation into a storage buffer, and returns the typed bins after asynchronous
    /// readback. It is intentionally separate from the texture graph until mixed texture/storage
    /// binding layouts are generalized.
    pub fn histogram_rgba8(&mut self, pixels: &[u8]) -> Result<Vec<u32>, WgpuBackendError> {
        if pixels.is_empty() || !pixels.len().is_multiple_of(4) {
            return Err(WgpuBackendError::StorageBufferRange);
        }
        let packed = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| u32::from_ne_bytes(*pixel))
            .flat_map(u32::to_ne_bytes)
            .collect::<Vec<_>>();
        let input = self.create_storage_buffer(StorageBufferDescriptor::storage_with_copy_dst(
            packed.len() as u64,
        ))?;
        let output = self.create_storage_buffer(StorageBufferDescriptor {
            size: 256 * 4,
            usage: StorageBufferUsage::STORAGE
                .union(StorageBufferUsage::COPY_DST)
                .union(StorageBufferUsage::COPY_SRC),
        })?;
        self.write_storage_buffer(&input, &packed)?;
        self.write_storage_buffer(&output, &vec![0_u8; 256 * 4])?;
        let pass = StorageComputePass::new(
            "rgba8 histogram",
            motionforge_algorithms::GPU_RGBA8_HISTOGRAM_STORAGE_WGSL,
            [
                StorageBufferBinding::read_only(&input),
                StorageBufferBinding::read_write(&output),
            ],
            [((pixels.len() / 4) as u32).div_ceil(64), 1, 1],
        )?;
        let (_submission, mut ticket) =
            self.execute_storage_compute_with_readback(&pass, &output, 0..output.size())?;
        let readback = loop {
            if let Some(readback) = self.poll_buffer_readback(&mut ticket)? {
                break readback;
            }
        };
        let result = readback.into_u32s()?;
        self.recycle_storage_buffer(input)?;
        self.recycle_storage_buffer(output)?;
        Ok(result)
    }

    pub(crate) fn create_graph_buffer(
        &mut self,
        descriptor: BufferDesc,
    ) -> Result<(wgpu::Buffer, bool), WgpuBackendError> {
        descriptor
            .validate()
            .map_err(WgpuBackendError::InvalidBufferDescriptor)?;
        if !descriptor.usage.contains(BufferUsage::STORAGE)
            && !descriptor.usage.contains(BufferUsage::INDIRECT)
        {
            return Err(WgpuBackendError::StorageBufferUsage {
                required: "STORAGE or INDIRECT",
            });
        }
        let maximum_size = if descriptor.usage.contains(BufferUsage::STORAGE) {
            self.storage_capabilities().max_storage_buffer_size
        } else {
            self.context.device().limits().max_buffer_size
        };
        if descriptor.size > maximum_size {
            return Err(WgpuBackendError::StorageBufferTooLarge {
                size: descriptor.size,
                maximum: maximum_size,
            });
        }
        if let Some(buffer) = self
            .storage_runtime
            .graph_buffers
            .get_mut(&descriptor)
            .and_then(Vec::pop)
        {
            self.release_idle_pool_resource(descriptor.size);
            return Ok((buffer, true));
        }
        let mut usage = wgpu::BufferUsages::empty();
        if descriptor.usage.contains(BufferUsage::STORAGE) {
            usage |= wgpu::BufferUsages::STORAGE;
        }
        if descriptor.usage.contains(BufferUsage::COPY_SRC) {
            usage |= wgpu::BufferUsages::COPY_SRC;
        }
        if descriptor.usage.contains(BufferUsage::COPY_DST) {
            usage |= wgpu::BufferUsages::COPY_DST;
        }
        if descriptor.usage.contains(BufferUsage::INDIRECT) {
            usage |= wgpu::BufferUsages::INDIRECT;
        }
        Ok((
            self.context
                .device()
                .create_buffer(&wgpu::BufferDescriptor {
                    label: Some("motionforge.graph.storage"),
                    size: descriptor.size,
                    usage,
                    mapped_at_creation: false,
                }),
            false,
        ))
    }

    pub(crate) fn recycle_graph_buffer(&mut self, descriptor: BufferDesc, buffer: wgpu::Buffer) {
        if self.admit_idle_pool_resource(descriptor.size) {
            self.storage_runtime
                .graph_buffers
                .entry(descriptor)
                .or_default()
                .push(buffer);
        }
    }

    pub(crate) fn encode_graph_buffer_compute(
        &mut self,
        encoder: &mut WgpuEncoder,
        pass: &BufferComputePass,
        source: Option<&str>,
        buffers: &HashMap<BufferId, wgpu::Buffer>,
    ) -> Result<(), WgpuBackendError> {
        if !pass.parameters.is_empty()
            || pass.bindings.iter().any(|binding| binding.range.is_some())
            || pass
                .bindings
                .iter()
                .enumerate()
                .any(|(index, binding)| binding.slot != index as u32)
        {
            return Err(WgpuBackendError::UnsupportedPass {
                label: format!(
                    "buffer compute '{}' requires sequential full-buffer bindings and no parameters",
                    pass.label
                ),
            });
        }
        let bindings = pass
            .bindings
            .iter()
            .map(|binding| {
                let buffer =
                    buffers
                        .get(&binding.buffer)
                        .ok_or(WgpuBackendError::UnknownBuffer {
                            buffer: binding.buffer,
                        })?;
                let descriptor = StorageBufferDescriptor::storage(buffer.size());
                let owned = StorageBuffer {
                    buffer: buffer.clone(),
                    descriptor,
                };
                Ok((owned, binding.access))
            })
            .collect::<Result<Vec<_>, WgpuBackendError>>()?;
        let pass_bindings = bindings
            .iter()
            .map(|(buffer, access)| match access {
                Access::Read => StorageBufferBinding::read_only(buffer),
                Access::Write | Access::ReadWrite => StorageBufferBinding::read_write(buffer),
            })
            .collect::<Vec<_>>();
        let storage_pass = StorageComputePass::new(
            pass.label.clone(),
            source.ok_or_else(|| WgpuBackendError::UnknownShader(pass.shader.as_str().into()))?,
            pass_bindings,
            pass.workgroups,
        )?;
        self.encode_storage_compute(encoder, &storage_pass)
    }

    pub(crate) fn encode_graph_indirect_buffer_compute(
        &mut self,
        encoder: &mut WgpuEncoder,
        pass: &IndirectBufferComputePass,
        source: Option<&str>,
        buffers: &HashMap<BufferId, wgpu::Buffer>,
    ) -> Result<(), WgpuBackendError> {
        if !pass.parameters.is_empty()
            || pass.bindings.iter().any(|binding| binding.range.is_some())
            || pass
                .bindings
                .iter()
                .enumerate()
                .any(|(index, binding)| binding.slot != index as u32)
        {
            return Err(WgpuBackendError::UnsupportedPass {
                label: format!(
                    "indirect buffer compute '{}' requires sequential full-buffer bindings and no parameters",
                    pass.label
                ),
            });
        }
        let bindings = pass
            .bindings
            .iter()
            .map(|binding| {
                let buffer =
                    buffers
                        .get(&binding.buffer)
                        .ok_or(WgpuBackendError::UnknownBuffer {
                            buffer: binding.buffer,
                        })?;
                let descriptor = StorageBufferDescriptor::storage(buffer.size());
                let owned = StorageBuffer {
                    buffer: buffer.clone(),
                    descriptor,
                };
                Ok((owned, binding.access))
            })
            .collect::<Result<Vec<_>, WgpuBackendError>>()?;
        let pass_bindings = bindings
            .iter()
            .map(|(buffer, access)| match access {
                Access::Read => StorageBufferBinding::read_only(buffer),
                Access::Write | Access::ReadWrite => StorageBufferBinding::read_write(buffer),
            })
            .collect::<Vec<_>>();
        let indirect =
            buffers
                .get(&pass.dispatch.buffer)
                .ok_or(WgpuBackendError::UnknownBuffer {
                    buffer: pass.dispatch.buffer,
                })?;
        let storage_pass = StorageComputePass::new_indirect(
            pass.label.clone(),
            source.ok_or_else(|| WgpuBackendError::UnknownShader(pass.shader.as_str().into()))?,
            pass_bindings,
            indirect,
            pass.dispatch.offset,
        )?;
        self.encode_storage_compute(encoder, &storage_pass)
    }

    /// Returns the storage-buffer limits available to this device.
    pub fn storage_capabilities(&self) -> WgpuStorageCapabilities {
        let limits = self.context.device().limits();
        WgpuStorageCapabilities {
            supports_storage_buffers: true,
            supports_storage_atomics: true,
            max_storage_buffer_size: limits.max_storage_buffer_binding_size,
            max_compute_workgroup_size: limits.max_compute_workgroup_size_x,
        }
    }

    /// Allocates a pooled storage buffer.
    pub fn create_storage_buffer(
        &mut self,
        descriptor: StorageBufferDescriptor,
    ) -> Result<StorageBuffer, WgpuBackendError> {
        self.validate_storage_descriptor(descriptor)?;
        let buffer = if let Some(buffer) = self
            .storage_runtime
            .pool
            .buffers
            .get_mut(&descriptor)
            .and_then(Vec::pop)
        {
            self.release_idle_pool_resource(descriptor.size);
            buffer
        } else {
            self.context
                .device()
                .create_buffer(&wgpu::BufferDescriptor {
                    label: Some("motionforge.storage"),
                    size: descriptor.size,
                    usage: descriptor.usage.to_wgpu(),
                    mapped_at_creation: false,
                })
        };
        Ok(StorageBuffer { buffer, descriptor })
    }

    /// Returns a completed buffer to the reusable storage pool.
    pub fn recycle_storage_buffer(
        &mut self,
        buffer: StorageBuffer,
    ) -> Result<(), WgpuBackendError> {
        self.validate_storage_descriptor(buffer.descriptor)?;
        if self.admit_idle_pool_resource(buffer.descriptor.size) {
            self.storage_runtime
                .pool
                .buffers
                .entry(buffer.descriptor)
                .or_default()
                .push(buffer.buffer);
        }
        Ok(())
    }

    /// Returns the number of pooled storage allocations.
    pub fn pooled_storage_buffer_count(&self) -> usize {
        self.storage_runtime
            .pool
            .buffers
            .values()
            .map(Vec::len)
            .sum()
    }

    /// Uploads bytes to a storage buffer without submitting a compute pass.
    pub fn write_storage_buffer(
        &self,
        buffer: &StorageBuffer,
        data: &[u8],
    ) -> Result<(), WgpuBackendError> {
        self.write_storage_buffer_at(buffer, 0, data)
    }

    /// Uploads bytes at an explicit buffer offset.
    pub fn write_storage_buffer_at(
        &self,
        buffer: &StorageBuffer,
        offset: u64,
        data: &[u8],
    ) -> Result<(), WgpuBackendError> {
        let size = u64::try_from(data.len()).map_err(|_| WgpuBackendError::StorageBufferRange)?;
        validate_range(buffer.size(), offset..offset.saturating_add(size))?;
        if !buffer
            .descriptor
            .usage
            .contains(StorageBufferUsage::COPY_DST)
        {
            return Err(WgpuBackendError::StorageBufferUsage {
                required: "COPY_DST",
            });
        }
        self.context
            .queue()
            .write_buffer(&buffer.buffer, offset, data);
        Ok(())
    }

    /// Executes a neutral graph and appends a logical buffer readback to that submission.
    pub fn execute_with_buffer_readback(
        &mut self,
        frame: &motionforge_core::FrameDesc,
        plan: &motionforge_gpu::RenderPlan,
        buffer: BufferId,
        range: Range<u64>,
    ) -> Result<(WgpuSubmission, BufferReadbackTicket), WgpuBackendError> {
        let mut encoder = <Self as motionforge_gpu::Backend>::begin_frame(self, frame)?;
        if let Err(error) =
            <Self as motionforge_gpu::Backend>::execute_plan(self, plan, &mut encoder)
        {
            <Self as motionforge_gpu::Backend>::abort(self, encoder);
            return Err(error);
        }
        let source = match self
            .frames
            .get(&encoder.slot_id)
            .and_then(|resources| resources.buffers.get(&buffer))
        {
            Some(source) => source.clone(),
            None => {
                <Self as motionforge_gpu::Backend>::abort(self, encoder);
                return Err(WgpuBackendError::UnknownBuffer { buffer });
            }
        };
        if let Err(error) = validate_range(source.size(), range.clone()) {
            <Self as motionforge_gpu::Backend>::abort(self, encoder);
            return Err(error);
        }
        if !range.start.is_multiple_of(4) || !range.end.is_multiple_of(4) {
            <Self as motionforge_gpu::Backend>::abort(self, encoder);
            return Err(WgpuBackendError::StorageBufferCopyAlignment);
        }
        let source_size = source.size();
        let source = StorageBuffer {
            buffer: source,
            descriptor: StorageBufferDescriptor::storage_with_copy_src(source_size),
        };
        let mut ticket = match self.prepare_buffer_readback(&mut encoder, &source, range) {
            Ok(ticket) => ticket,
            Err(error) => {
                <Self as motionforge_gpu::Backend>::abort(self, encoder);
                return Err(error);
            }
        };
        let submission = <Self as motionforge_gpu::Backend>::submit(self, encoder)?;
        self.arm_buffer_readback(&mut ticket);
        Ok((submission, ticket))
    }

    /// Executes one standalone storage dispatch and appends a buffer copy to the same submission.
    pub fn execute_storage_compute_with_readback(
        &mut self,
        pass: &StorageComputePass<'_>,
        output: &StorageBuffer,
        range: Range<u64>,
    ) -> Result<(WgpuSubmission, BufferReadbackTicket), WgpuBackendError> {
        if !output
            .descriptor
            .usage
            .contains(StorageBufferUsage::COPY_SRC)
        {
            return Err(WgpuBackendError::StorageBufferUsage {
                required: "COPY_SRC",
            });
        }
        validate_range(output.size(), range.clone())?;
        if !range.start.is_multiple_of(4) || !range.end.is_multiple_of(4) {
            return Err(WgpuBackendError::StorageBufferCopyAlignment);
        }
        let mut encoder = self.begin_storage_encoder();
        self.encode_storage_compute(&mut encoder, pass)?;
        let mut ticket = self.prepare_buffer_readback(&mut encoder, output, range)?;
        let submission = self.submit_storage_encoder(encoder)?;
        self.arm_buffer_readback(&mut ticket);
        Ok((submission, ticket))
    }

    /// Executes a bounded fixed number of storage dispatches in one GPU submission.
    ///
    /// No host readback or implicit synchronization occurs between iterations, which makes this
    /// suitable for wavefront propagation and fixed-point solvers.
    pub fn execute_storage_compute_iterations_with_readback(
        &mut self,
        pass: &StorageComputePass<'_>,
        output: &StorageBuffer,
        range: Range<u64>,
        iterations: u32,
    ) -> Result<(WgpuSubmission, BufferReadbackTicket), WgpuBackendError> {
        if iterations == 0 {
            return Err(WgpuBackendError::InvalidStorageIterations);
        }
        if !output
            .descriptor
            .usage
            .contains(StorageBufferUsage::COPY_SRC)
        {
            return Err(WgpuBackendError::StorageBufferUsage {
                required: "COPY_SRC",
            });
        }
        validate_range(output.size(), range.clone())?;
        if !range.start.is_multiple_of(4) || !range.end.is_multiple_of(4) {
            return Err(WgpuBackendError::StorageBufferCopyAlignment);
        }
        let mut encoder = self.begin_storage_encoder();
        for _ in 0..iterations {
            self.encode_storage_compute(&mut encoder, pass)?;
        }
        let mut ticket = self.prepare_buffer_readback(&mut encoder, output, range)?;
        let submission = self.submit_storage_encoder(encoder)?;
        self.arm_buffer_readback(&mut ticket);
        Ok((submission, ticket))
    }

    /// Polls a buffer readback without blocking.
    pub fn poll_buffer_readback(
        &mut self,
        ticket: &mut BufferReadbackTicket,
    ) -> Result<Option<BufferReadback>, WgpuBackendError> {
        self.context
            .device()
            .poll(wgpu::PollType::Poll)
            .map_err(|error| WgpuBackendError::Poll(error.to_string()))?;
        match ticket.receiver.try_recv() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => return Err(WgpuBackendError::Map(error.to_string())),
            Err(mpsc::TryRecvError::Empty) => return Ok(None),
            Err(mpsc::TryRecvError::Disconnected) => {
                return Err(WgpuBackendError::Map("readback callback was lost".into()));
            }
        }
        let buffer = ticket
            .buffer
            .as_ref()
            .expect("completed buffer readback owns its staging buffer");
        let mapped = buffer
            .slice(..)
            .get_mapped_range()
            .map_err(|error| WgpuBackendError::Map(error.to_string()))?;
        let bytes = mapped[..ticket.size as usize].to_vec();
        drop(mapped);
        buffer.unmap();
        let buffer = ticket
            .buffer
            .take()
            .expect("completed buffer readback owns its staging buffer");
        if self.admit_idle_pool_resource(ticket.buffer_size) {
            self.storage_runtime
                .readback_pool
                .entry(ticket.buffer_size)
                .or_default()
                .push(buffer);
        }
        Ok(Some(BufferReadback::new(bytes, ticket.offset)))
    }

    fn validate_storage_descriptor(
        &self,
        descriptor: StorageBufferDescriptor,
    ) -> Result<(), WgpuBackendError> {
        if descriptor.size == 0 {
            return Err(WgpuBackendError::InvalidStorageBufferSize);
        }
        if !descriptor.usage.contains(StorageBufferUsage::STORAGE) {
            return Err(WgpuBackendError::StorageBufferUsage {
                required: "STORAGE",
            });
        }
        if descriptor.size > self.storage_capabilities().max_storage_buffer_size {
            return Err(WgpuBackendError::StorageBufferTooLarge {
                size: descriptor.size,
                maximum: self.storage_capabilities().max_storage_buffer_size,
            });
        }
        Ok(())
    }

    fn begin_storage_encoder(&self) -> WgpuEncoder {
        WgpuEncoder {
            slot_id: u64::MAX,
            command: Some(self.context.device().create_command_encoder(
                &wgpu::CommandEncoderDescriptor {
                    label: Some("motionforge.storage.encoder"),
                },
            )),
            upload_buffers: Vec::new(),
            allocation_logical_slot_reuse: 0,
            allocation_resource_handle_reuse: 0,
            tracks_graph_allocations: false,
            pinned_readback_textures: Default::default(),
            allow_transient_texture_aliasing: false,
            skip_runtime_repeat_regions: false,
            preserve_existing_buffers: false,
            pass_filter: None,
            step_filter: None,
            retains_runtime_slot: false,
            parameter_snapshot: None,
        }
    }

    fn encode_storage_compute(
        &mut self,
        encoder: &mut WgpuEncoder,
        pass: &StorageComputePass<'_>,
    ) -> Result<(), WgpuBackendError> {
        let accesses = pass
            .bindings
            .iter()
            .map(|binding| binding.access)
            .collect::<Vec<_>>();
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        std::hash::Hash::hash(&pass.shader, &mut hasher);
        std::hash::Hash::hash(&accesses, &mut hasher);
        let key = StoragePipelineKey {
            shader_hash: std::hash::Hasher::finish(&hasher),
            accesses: accesses.clone(),
        };
        if !self.storage_runtime.pipelines.contains_key(&key) {
            let layout = self.storage_layout(&accesses);
            let module = self
                .context
                .device()
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(&pass.label),
                    source: wgpu::ShaderSource::Wgsl(pass.shader.as_str().into()),
                });
            let pipeline_layout =
                self.context
                    .device()
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("motionforge.storage.pipeline-layout"),
                        bind_group_layouts: &[Some(&layout)],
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
            self.storage_runtime.pipelines.insert(key.clone(), pipeline);
        }
        let layout = self.storage_layout(&accesses);
        let entries = pass
            .bindings
            .iter()
            .enumerate()
            .map(|(index, binding)| wgpu::BindGroupEntry {
                binding: index as u32,
                resource: binding.buffer.buffer.as_entire_binding(),
            })
            .collect::<Vec<_>>();
        let bind_group = self
            .context
            .device()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&pass.label),
                layout: &layout,
                entries: &entries,
            });
        let pipeline = self
            .storage_runtime
            .pipelines
            .get(&key)
            .expect("storage pipeline inserted before dispatch");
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
        if let Some((indirect, offset)) = pass.indirect {
            compute.dispatch_workgroups_indirect(indirect, offset);
        } else {
            compute.dispatch_workgroups(pass.workgroups[0], pass.workgroups[1], pass.workgroups[2]);
        }
        Ok(())
    }

    fn storage_layout(&mut self, accesses: &[StorageBufferAccess]) -> wgpu::BindGroupLayout {
        if let Some(layout) = self.storage_runtime.layouts.get(accesses) {
            return layout.clone();
        }
        let entries = accesses
            .iter()
            .enumerate()
            .map(|(index, access)| wgpu::BindGroupLayoutEntry {
                binding: index as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage {
                        read_only: matches!(access, StorageBufferAccess::ReadOnly),
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect::<Vec<_>>();
        let layout =
            self.context
                .device()
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("motionforge.storage.bindings"),
                    entries: &entries,
                });
        self.storage_runtime
            .layouts
            .insert(accesses.to_vec(), layout.clone());
        layout
    }

    fn prepare_buffer_readback(
        &mut self,
        encoder: &mut WgpuEncoder,
        source: &StorageBuffer,
        range: Range<u64>,
    ) -> Result<BufferReadbackTicket, WgpuBackendError> {
        let size = range.end - range.start;
        let staging = if let Some(buffer) = self
            .storage_runtime
            .readback_pool
            .get_mut(&size)
            .and_then(Vec::pop)
        {
            self.release_idle_pool_resource(size);
            buffer
        } else {
            self.context
                .device()
                .create_buffer(&wgpu::BufferDescriptor {
                    label: Some("motionforge.storage.readback"),
                    size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                })
        };
        let command = encoder
            .command
            .as_mut()
            .ok_or(WgpuBackendError::NoActiveFrame)?;
        command.copy_buffer_to_buffer(&source.buffer, range.start, &staging, 0, size);
        let (sender, receiver) = mpsc::channel();
        Ok(BufferReadbackTicket {
            buffer: Some(staging),
            map_sender: Some(sender),
            receiver,
            buffer_size: size,
            offset: range.start,
            size,
        })
    }

    pub(crate) fn append_graph_buffer_readback(
        &mut self,
        encoder: &mut WgpuEncoder,
        buffer: BufferId,
        range: Range<u64>,
    ) -> Result<BufferReadbackTicket, WgpuBackendError> {
        let source = self
            .frames
            .get(&encoder.slot_id)
            .and_then(|resources| resources.buffers.get(&buffer))
            .cloned()
            .ok_or(WgpuBackendError::UnknownBuffer { buffer })?;
        validate_range(source.size(), range.clone())?;
        if !range.start.is_multiple_of(4) || !range.end.is_multiple_of(4) {
            return Err(WgpuBackendError::StorageBufferCopyAlignment);
        }
        let source_size = source.size();
        let source = StorageBuffer {
            buffer: source,
            descriptor: StorageBufferDescriptor::storage_with_copy_src(source_size),
        };
        self.prepare_buffer_readback(encoder, &source, range)
    }

    pub(crate) fn arm_buffer_readback(&self, ticket: &mut BufferReadbackTicket) {
        let sender = ticket
            .map_sender
            .take()
            .expect("buffer readback is armed once");
        ticket
            .buffer
            .as_ref()
            .expect("buffer readback owns its staging buffer")
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
    }

    fn submit_storage_encoder(
        &self,
        encoder: WgpuEncoder,
    ) -> Result<WgpuSubmission, WgpuBackendError> {
        let command = encoder.command.ok_or(WgpuBackendError::NoActiveFrame)?;
        self.context.queue().submit([command.finish()]);
        let (sender, receiver) = mpsc::channel();
        self.context.queue().on_submitted_work_done(move || {
            let _ = sender.send(());
        });
        Ok(WgpuSubmission {
            receiver,
            slot_id: u64::MAX,
            upload_buffers: Vec::new(),
        })
    }
}

/// Storage and workgroup capabilities available to the created wgpu device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WgpuStorageCapabilities {
    /// Whether storage buffers can be allocated and bound.
    pub supports_storage_buffers: bool,
    /// Whether portable `atomic<u32>` storage operations are available.
    pub supports_storage_atomics: bool,
    /// Maximum single storage-buffer binding size enabled on the device.
    pub max_storage_buffer_size: u64,
    /// Maximum workgroup size along X.
    pub max_compute_workgroup_size: u32,
}

fn validate_range(size: u64, range: Range<u64>) -> Result<(), WgpuBackendError> {
    if range.start > range.end || range.end > size {
        return Err(WgpuBackendError::StorageBufferRange);
    }
    Ok(())
}
