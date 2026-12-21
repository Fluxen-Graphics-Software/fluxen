//! GPU execution backend for Fluxen using wgpu.
//!
//! This backend manages GPU resources, graph submission and readback. GPU execution
//! requires a compatible wgpu adapter. Applications normally enable the `wgpu` feature
//! of `fluxen` and use `GraphSession`; the `fluxen::wgpu` namespace exposes backend
//! integration for advanced callers.

mod backend;
mod error;
mod storage;

pub use backend::{
    GpuHistory, GpuTemporalSession, OutputReadback, OutputReadbackRequest, OutputReadbackTicket,
    ReadbackTicket, TemporalExecution, TemporalSessionError, WgpuBackend, WgpuEncoder,
    WgpuHostTensorBridge, WgpuSubmission,
};
pub use error::WgpuBackendError;
pub use storage::{
    BufferReadback, BufferReadbackTicket, StorageBuffer, StorageBufferAccess, StorageBufferBinding,
    StorageBufferDescriptor, StorageBufferUsage, StorageComputePass, WgpuStorageCapabilities,
};

use std::{error::Error, fmt};

pub(crate) struct GraphicsContext {
    _instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
}

#[derive(Debug)]
pub(crate) enum GraphicsContextError {
    EmptyBackendSelection,
    Adapter(wgpu::RequestAdapterError),
    Device(wgpu::RequestDeviceError),
}

impl fmt::Display for GraphicsContextError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyBackendSelection => {
                write!(formatter, "WGPU_BACKEND selects no recognized backend")
            }
            Self::Adapter(error) => write!(formatter, "failed to acquire a GPU adapter: {error}"),
            Self::Device(error) => write!(formatter, "failed to create the GPU device: {error}"),
        }
    }
}

impl Error for GraphicsContextError {}

impl GraphicsContext {
    pub(crate) fn new() -> Result<Self, GraphicsContextError> {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = descriptor.backends.with_env();
        if descriptor.backends.is_empty() {
            return Err(GraphicsContextError::EmptyBackendSelection);
        }
        let instance = wgpu::Instance::new(descriptor);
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
            _instance: instance,
            adapter,
            device,
            queue,
        })
    }

    pub(crate) fn adapter(&self) -> &wgpu::Adapter {
        &self.adapter
    }

    pub(crate) fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub(crate) fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }
}
