use crate::{GraphicsContext, GraphicsContextError};
use motionforge_algorithms::{GAUSSIAN_HORIZONTAL_WGSL, GAUSSIAN_VERTICAL_WGSL, SOBEL_WGSL};
use motionforge_core::{FrameDesc, PixelFormat, ResourceDimension, TextureDesc};
use motionforge_gpu::{Backend, Pass, RenderPlan, SubmissionStatus, TextureId};
use std::{collections::HashMap, error::Error, fmt};

/// Completion token for a submitted wgpu command buffer.
pub struct WgpuSubmission {
    receiver: std::sync::mpsc::Receiver<()>,
}

/// An in-flight RGBA8 texture readback.
pub struct ReadbackTicket {
    buffer: wgpu::Buffer,
    receiver: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
}

/// The concrete backend that executes MotionForge render plans on wgpu.
pub struct WgpuBackend {
    context: GraphicsContext,
    bind_group_layout: wgpu::BindGroupLayout,
    pipelines: HashMap<String, wgpu::ComputePipeline>,
    shader_sources: HashMap<String, String>,
    textures: HashMap<TextureId, wgpu::Texture>,
    texture_descs: HashMap<TextureId, TextureDesc>,
    texture_pool: HashMap<TextureDesc, Vec<wgpu::Texture>>,
}

impl WgpuBackend {
    /// Creates a headless backend with a reusable pipeline layout and empty resource set.
    pub fn new() -> Result<Self, WgpuBackendError> {
        let context = GraphicsContext::new().map_err(WgpuBackendError::Context)?;
        let bind_group_layout =
            context
                .device()
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("motionforge.plan.bindings"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::StorageTexture {
                                access: wgpu::StorageTextureAccess::WriteOnly,
                                format: wgpu::TextureFormat::Rgba8Unorm,
                                view_dimension: wgpu::TextureViewDimension::D2,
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
                    ],
                });

        Ok(Self {
            context,
            bind_group_layout,
            pipelines: HashMap::new(),
            shader_sources: HashMap::new(),
            textures: HashMap::new(),
            texture_descs: HashMap::new(),
            texture_pool: HashMap::new(),
        })
    }

    /// Returns the selected adapter.
    pub fn adapter(&self) -> &wgpu::Adapter {
        self.context.adapter()
    }

    /// Returns the number of physical textures currently retained for the active plan.
    pub fn texture_count(&self) -> usize {
        self.textures.len()
    }

    /// Returns the number of physical textures available for reuse.
    pub fn pooled_texture_count(&self) -> usize {
        self.texture_pool.values().map(Vec::len).sum()
    }

    /// Registers a custom compute shader using the plan binding contract.
    pub fn register_wgsl(&mut self, shader: &str, source: impl Into<String>) {
        self.shader_sources.insert(shader.to_owned(), source.into());
        self.pipelines.remove(shader);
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
                self.recycle_textures();
                return Ok(output);
            }
        }
    }

    /// Starts copying an RGBA8 texture into a persistently owned staging buffer.
    pub fn begin_readback_rgba8(
        &self,
        texture: TextureId,
        width: u32,
        height: u32,
    ) -> Result<ReadbackTicket, WgpuBackendError> {
        let source = self
            .textures
            .get(&texture)
            .ok_or(WgpuBackendError::UnknownTexture { texture })?;
        let device = self.context.device();
        let queue = self.context.queue();
        let padded_bytes_per_row = (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("motionforge.plan.readback"),
            size: padded_bytes_per_row as u64 * height as u64,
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
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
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
            padded_bytes_per_row,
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
        let padded_bytes_per_row = ticket.padded_bytes_per_row;
        let mut output = vec![0_u8; width as usize * height as usize * 4];
        for row in 0..height as usize {
            let source_start = row * padded_bytes_per_row as usize;
            let target_start = row * width as usize * 4;
            output[target_start..target_start + width as usize * 4]
                .copy_from_slice(&mapped[source_start..source_start + width as usize * 4]);
        }
        drop(mapped);
        ticket.buffer.unmap();
        Ok(Some(output))
    }

    fn ensure_pipeline(
        &mut self,
        shader: &motionforge_gpu::ShaderId,
    ) -> Result<&wgpu::ComputePipeline, WgpuBackendError> {
        if !self.pipelines.contains_key(shader.as_str()) {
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
                .or(builtin)
                .ok_or_else(|| WgpuBackendError::UnknownShader(shader.as_str().to_owned()))?;
            let device = self.context.device();
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(shader.as_str()),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("motionforge.plan.pipeline-layout"),
                bind_group_layouts: &[Some(&self.bind_group_layout)],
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
            self.pipelines.insert(shader.as_str().to_owned(), pipeline);
        }
        Ok(self
            .pipelines
            .get(shader.as_str())
            .expect("pipeline inserted before lookup"))
    }

    fn create_texture(&mut self, desc: TextureDesc) -> Result<wgpu::Texture, WgpuBackendError> {
        if desc.dimension != ResourceDimension::D2 || desc.format != PixelFormat::Rgba8 {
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
                    depth_or_array_layers: 1,
                },
                mip_level_count: desc.mip_levels,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            }))
    }

    fn recycle_textures(&mut self) {
        let textures = std::mem::take(&mut self.textures);
        let descriptions = std::mem::take(&mut self.texture_descs);
        for (id, texture) in textures {
            if let Some(desc) = descriptions.get(&id) {
                self.texture_pool.entry(*desc).or_default().push(texture);
            }
        }
    }
}

impl Backend for WgpuBackend {
    type Error = WgpuBackendError;
    type Encoder = wgpu::CommandEncoder;
    type Submission = WgpuSubmission;

    fn begin_frame(&mut self, frame: &FrameDesc) -> Result<Self::Encoder, Self::Error> {
        frame.validate().map_err(WgpuBackendError::InvalidFrame)?;
        if !self.textures.is_empty() {
            return Err(WgpuBackendError::ResourcesInFlight);
        }
        Ok(self
            .context
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("motionforge.plan.encoder"),
            }))
    }

    fn execute_plan(
        &mut self,
        plan: &RenderPlan,
        encoder: &mut Self::Encoder,
    ) -> Result<(), Self::Error> {
        for resource in plan.textures() {
            let texture = self.create_texture(resource.desc)?;
            self.textures.insert(resource.id, texture);
            self.texture_descs.insert(resource.id, resource.desc);
        }

        for pass in plan.passes() {
            match pass {
                Pass::Upload { texture, data } => {
                    let target = self
                        .textures
                        .get(texture)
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
                            depth_or_array_layers: 1,
                        },
                    );
                }
                Pass::Compute(compute) => {
                    if compute.reads.len() != 1
                        || compute.writes.len() != 1
                        || compute.parameters.is_empty()
                    {
                        return Err(WgpuBackendError::UnsupportedPass {
                            label: compute.label.clone(),
                        });
                    }
                    let input = self.textures.get(&compute.reads[0]).ok_or(
                        WgpuBackendError::UnknownTexture {
                            texture: compute.reads[0],
                        },
                    )?;
                    let output = self.textures.get(&compute.writes[0]).ok_or(
                        WgpuBackendError::UnknownTexture {
                            texture: compute.writes[0],
                        },
                    )?;
                    let input_view = input.create_view(&wgpu::TextureViewDescriptor::default());
                    let output_view = output.create_view(&wgpu::TextureViewDescriptor::default());
                    let parameters = self
                        .context
                        .device()
                        .create_buffer(&wgpu::BufferDescriptor {
                            label: Some("motionforge.plan.parameters"),
                            size: compute.parameters.len() as u64,
                            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        });
                    self.context
                        .queue()
                        .write_buffer(&parameters, 0, &compute.parameters);
                    let bindings =
                        self.context
                            .device()
                            .create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some(&compute.label),
                                layout: &self.bind_group_layout,
                                entries: &[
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
                                ],
                            });
                    let pipeline = self.ensure_pipeline(&compute.shader)?;
                    let mut compute_pass =
                        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some(&compute.label),
                            timestamp_writes: None,
                        });
                    compute_pass.set_pipeline(pipeline);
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
        self.context.queue().submit([encoder.finish()]);
        let (sender, receiver) = std::sync::mpsc::channel();
        self.context.queue().on_submitted_work_done(move || {
            let _ = sender.send(());
        });
        Ok(WgpuSubmission { receiver })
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
            Ok(()) => Ok(SubmissionStatus::Ready),
            Err(std::sync::mpsc::TryRecvError::Empty) => Ok(SubmissionStatus::Pending),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                Err(WgpuBackendError::SubmissionLost)
            }
        }
    }
}

/// Errors returned by the plan-driven wgpu backend.
#[derive(Debug)]
pub enum WgpuBackendError {
    /// The wgpu context could not be created.
    Context(GraphicsContextError),
    /// The input frame descriptor is invalid.
    InvalidFrame(motionforge_core::DescriptorError),
    /// A graph resource is not available to the backend.
    UnknownTexture { texture: TextureId },
    /// A graph pass requires an operation not supported by this initial backend slice.
    UnsupportedPass { label: String },
    /// A graph texture is outside the initial RGBA8 2D backend slice.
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
    /// The previous frame still owns physical resources that were not retired.
    ResourcesInFlight,
    /// The runtime completion callback disappeared before reporting completion.
    SubmissionLost,
}

impl fmt::Display for WgpuBackendError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Context(error) => write!(formatter, "GPU context failed: {error}"),
            Self::InvalidFrame(error) => write!(formatter, "invalid frame: {error}"),
            Self::UnknownTexture { texture } => write!(formatter, "unknown texture {texture:?}"),
            Self::UnsupportedPass { label } => write!(formatter, "unsupported pass: {label}"),
            Self::UnsupportedTexture { dimension, format } => {
                write!(formatter, "unsupported texture {dimension:?} {format:?}")
            }
            Self::UnknownShader(shader) => write!(formatter, "unknown shader: {shader}"),
            Self::Map(error) => write!(formatter, "readback mapping failed: {error}"),
            Self::Poll(error) => write!(formatter, "device polling failed: {error}"),
            Self::ResourcesInFlight => {
                formatter.write_str("previous frame resources are still in flight")
            }
            Self::SubmissionLost => formatter.write_str("GPU submission completion was lost"),
        }
    }
}

impl Error for WgpuBackendError {}

#[cfg(test)]
mod tests {
    use super::*;
    use motionforge_algorithms::{GaussianBlur, blur_rgba8};
    use motionforge_core::{AlphaMode, ColorMetadata, ColorSpace, TextureUsage, Timestamp};
    use motionforge_gpu::{Executor, RenderGraph};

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
}
