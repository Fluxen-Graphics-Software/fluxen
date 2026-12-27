//! Native Metal executor for Fluxen render plans on macOS.
//!
//! This backend owns Metal resources, encodes declared graph work, and reports unsupported
//! operations through typed errors. It is exposed by the `fluxen::metal` facade feature.

use std::{
    collections::HashMap,
    error::Error,
    ffi::{CStr, CString},
    fmt, ptr, slice,
};

#[cfg(target_os = "macos")]
mod native {
    use super::*;
    use fluxen_core::{
        BorderPolicy, FrameDesc, PixelFormat, ResourceDimension, TextureDesc, TextureUsage,
    };
    use fluxen_gpu::{
        Backend, BackendCapabilities, Pass, PlanStep, RenderPlan, SubmissionStatus,
        TensorConversionExecution, TensorConversionKind, TextureId, TileExecutionPlan,
        TilePassCompatibility,
    };
    use fluxen_metal_sys as sys;
    use naga::{back::msl, front::wgsl, valid};

    const DIMS: &[ResourceDimension] = &[ResourceDimension::D2, ResourceDimension::D3];
    const FORMATS: &[PixelFormat] = &[
        PixelFormat::Rgba8,
        PixelFormat::Rgba16,
        PixelFormat::Rgba16Float,
        PixelFormat::Rgba32Float,
        PixelFormat::R16Float,
        PixelFormat::R32Float,
    ];

    fn metal_texture_usage(desc: TextureDesc) -> u32 {
        let mut usage = 0;
        if desc.usage.contains(TextureUsage::SAMPLED) {
            usage |= 1;
        }
        if desc.usage.contains(TextureUsage::STORAGE) {
            usage |= 2;
        }
        if desc.usage.contains(TextureUsage::COLOR_ATTACHMENT) {
            usage |= 4;
        }
        usage
    }

    struct Handle(sys::Handle);
    unsafe impl Send for Handle {}
    unsafe impl Sync for Handle {}
    impl Handle {
        fn new(value: sys::Handle) -> Option<Self> {
            (!value.is_null()).then_some(Self(value))
        }
        fn raw(&self) -> sys::Handle {
            self.0
        }

        fn retained(&self) -> Self {
            unsafe { sys::mf_handle_retain(self.0) };
            Self(self.0)
        }
    }
    impl Drop for Handle {
        fn drop(&mut self) {
            unsafe { sys::mf_handle_release(self.0) }
        }
    }

    struct Resources {
        textures: HashMap<TextureId, Handle>,
        descriptors: HashMap<TextureId, TextureDesc>,
        uploads: Vec<Handle>,
    }

    /// Completion token for one submitted Metal frame.
    pub struct MetalSubmission {
        command: Handle,
        resources: Resources,
    }
    /// Encoder for one Metal frame.
    pub struct MetalEncoder {
        command: Handle,
        resources: Resources,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct MetalTileUniforms {
        core: [u32; 4],
        source: [u32; 4],
        padding: [u32; 4],
        image_and_policy: [u32; 4],
        halo: [u32; 4],
        border_color: [f32; 4],
    }

    impl MetalTileUniforms {
        fn from_dispatch(dispatch: fluxen_gpu::TileDispatch, extent: fluxen_core::Extent) -> Self {
            let window = dispatch.window();
            let (border_policy, border_color) = match dispatch.border_policy() {
                BorderPolicy::Clamp => (0, [0.0; 4]),
                BorderPolicy::Mirror => (1, [0.0; 4]),
                BorderPolicy::Wrap => (2, [0.0; 4]),
                BorderPolicy::Constant(color) => (3, color),
                BorderPolicy::Transparent => (4, [0.0; 4]),
            };
            Self {
                core: [
                    window.core.x,
                    window.core.y,
                    window.core.width,
                    window.core.height,
                ],
                source: [
                    window.source.x,
                    window.source.y,
                    window.source.width,
                    window.source.height,
                ],
                padding: window.padding,
                image_and_policy: [extent.width, extent.height, extent.depth, border_policy],
                halo: [dispatch.compatibility().halo_radius(), 0, 0, 0],
                border_color,
            }
        }
    }

    /// Errors returned by the native Metal backend.
    #[derive(Debug)]
    pub enum MetalError {
        /// No system Metal device exists.
        DeviceUnavailable,
        /// A resource is outside Metal's advertised capabilities.
        UnsupportedTexture {
            /// Requested logical texture dimension.
            dimension: ResourceDimension,
            /// Requested texture pixel format.
            format: PixelFormat,
        },
        /// A graph pass cannot be represented by the backend.
        UnsupportedPass {
            /// Label identifying the unsupported graph pass.
            label: String,
        },
        /// A host-staged tensor conversion is deferred to the provider bridge.
        UnsupportedTensorConversion {
            /// Label identifying the conversion pass.
            label: String,
            /// Tensor conversion requested by the graph.
            kind: TensorConversionKind,
        },
        /// A tile-coordinate shader ABI cannot be executed by this native bridge.
        UnsupportedTileExecution {
            /// Index of the pass in the compiled plan.
            pass_index: usize,
            /// Label identifying the pass.
            label: String,
            /// Explanation of the unsupported tile contract.
            reason: &'static str,
        },
        /// No dedicated MSL source was registered for a tile shader.
        MissingTileShader(String),
        /// No MSL source was registered for a shader ID.
        MissingShader(String),
        /// Metal rejected a shader or pipeline.
        Pipeline(String),
        /// A graph texture is unknown.
        UnknownTexture(TextureId),
        /// Upload bytes do not match the texture descriptor.
        UploadLength {
            /// Required upload length in bytes.
            expected: usize,
            /// Supplied upload length in bytes.
            actual: usize,
        },
        /// The native bridge rejected an operation.
        Bridge(String),
    }

    impl fmt::Display for MetalError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                Self::DeviceUnavailable => f.write_str("Metal device unavailable"),
                Self::UnsupportedTexture { dimension, format } => {
                    write!(f, "unsupported Metal texture {dimension:?} {format:?}")
                }
                Self::UnsupportedPass { label } => write!(f, "unsupported Metal pass: {label}"),
                Self::UnsupportedTensorConversion { label, kind } => write!(
                    f,
                    "unsupported Metal tensor conversion {label:?} ({kind:?})"
                ),
                Self::UnsupportedTileExecution {
                    pass_index,
                    label,
                    reason,
                } => write!(
                    f,
                    "unsupported Metal tiled execution for pass {pass_index} ({label}): {reason}"
                ),
                Self::MissingTileShader(shader) => {
                    write!(f, "missing native MSL tile shader: {shader}")
                }
                Self::MissingShader(shader) => write!(f, "missing native MSL shader: {shader}"),
                Self::Pipeline(error) => write!(f, "Metal pipeline failed: {error}"),
                Self::UnknownTexture(texture) => write!(f, "unknown Metal texture {texture:?}"),
                Self::UploadLength { expected, actual } => {
                    write!(f, "Metal upload has {actual} bytes, expected {expected}")
                }
                Self::Bridge(error) => write!(f, "Metal bridge failed: {error}"),
            }
        }
    }
    impl Error for MetalError {}

    struct CachedPipeline {
        plan_wgsl: Option<String>,
        handle: Handle,
    }

    /// Native Metal backend using the Objective-C++ bridge.
    pub struct MetalBackend {
        device: Handle,
        queue: Handle,
        shaders: HashMap<String, String>,
        tile_shaders: HashMap<String, String>,
        pipelines: HashMap<String, CachedPipeline>,
        tile_pipelines: HashMap<String, Handle>,
    }

    impl MetalBackend {
        /// Creates a backend using the system default device.
        pub fn new() -> Result<Self, MetalError> {
            let device = Handle::new(unsafe { sys::mf_device_create() })
                .ok_or(MetalError::DeviceUnavailable)?;
            let queue = Handle::new(unsafe { sys::mf_queue_create(device.raw()) })
                .ok_or_else(|| MetalError::Bridge("queue creation failed".into()))?;
            Ok(Self {
                device,
                queue,
                shaders: HashMap::new(),
                tile_shaders: HashMap::new(),
                pipelines: HashMap::new(),
                tile_pipelines: HashMap::new(),
            })
        }

        /// Registers MSL source for a logical shader identifier.
        pub fn register_msl(&mut self, shader: impl Into<String>, source: impl Into<String>) {
            let shader = shader.into();
            self.pipelines.remove(&shader);
            self.shaders.insert(shader, source.into());
        }

        /// Registers dedicated MSL for the tile-coordinate ABI of a logical shader.
        pub fn register_tile_msl(&mut self, shader: impl Into<String>, source: impl Into<String>) {
            let shader = shader.into();
            self.tile_pipelines.remove(&shader);
            self.tile_shaders.insert(shader, source.into());
        }

        /// Reads a packed output texture after its submission completes.
        pub fn readback(
            &self,
            submission: &MetalSubmission,
            texture: TextureId,
        ) -> Result<Vec<u8>, MetalError> {
            let desc = submission
                .resources
                .descriptors
                .get(&texture)
                .ok_or(MetalError::UnknownTexture(texture))?;
            let source = submission
                .resources
                .textures
                .get(&texture)
                .ok_or(MetalError::UnknownTexture(texture))?;
            let size = desc
                .extent
                .element_count()
                .and_then(|n| n.checked_mul(desc.format.bytes_per_texel()))
                .ok_or_else(|| MetalError::Bridge("readback size overflow".into()))?;
            let buffer =
                Handle::new(unsafe { sys::mf_buffer_create(self.device.raw(), size, ptr::null()) })
                    .ok_or_else(|| MetalError::Bridge("readback buffer creation failed".into()))?;
            let command =
                Handle::new(unsafe { sys::mf_command_buffer_create(self.queue.raw()) })
                    .ok_or_else(|| MetalError::Bridge("readback command creation failed".into()))?;
            if !unsafe {
                sys::mf_blit_readback(
                    command.raw(),
                    source.raw(),
                    buffer.raw(),
                    desc.extent.width,
                    desc.extent.height,
                    desc.extent.depth,
                    desc.format.bytes_per_texel(),
                )
            } {
                return Err(MetalError::Bridge("readback encoding failed".into()));
            }
            unsafe {
                sys::mf_command_buffer_commit(command.raw());
                sys::mf_command_buffer_wait(command.raw());
            }
            let contents = unsafe { sys::mf_buffer_contents(buffer.raw()) };
            if contents.is_null() {
                return Err(MetalError::Bridge(
                    "readback buffer is not CPU-visible".into(),
                ));
            }
            Ok(unsafe { slice::from_raw_parts(contents, size) }.to_vec())
        }

        /// Reads an RGBA8 output after its submission completes.
        pub fn readback_rgba8(
            &self,
            submission: &MetalSubmission,
            texture: TextureId,
            width: u32,
            height: u32,
        ) -> Result<Vec<u8>, MetalError> {
            let bytes = self.readback(submission, texture)?;
            let expected = width as usize * height as usize * 4;
            if bytes.len() != expected {
                return Err(MetalError::UploadLength {
                    expected,
                    actual: bytes.len(),
                });
            }
            Ok(bytes)
        }

        fn create_texture(&self, desc: TextureDesc) -> Result<Handle, MetalError> {
            if !DIMS.contains(&desc.dimension)
                || !FORMATS.contains(&desc.format)
                || desc.mip_levels != 1
                || desc.array_layers != 1
            {
                return Err(MetalError::UnsupportedTexture {
                    dimension: desc.dimension,
                    format: desc.format,
                });
            }
            Handle::new(unsafe {
                sys::mf_texture_create(
                    self.device.raw(),
                    desc.extent.width,
                    desc.extent.height,
                    desc.extent.depth,
                    if desc.dimension == ResourceDimension::D3 {
                        3
                    } else {
                        2
                    },
                    desc.format as u32,
                    metal_texture_usage(desc),
                )
            })
            .ok_or_else(|| MetalError::Bridge("texture creation failed".into()))
        }

        fn create_pipeline(
            &mut self,
            shader: &str,
            plan_source: Option<&str>,
        ) -> Result<Handle, MetalError> {
            let registered = self.shaders.get(shader);
            let wgsl = plan_source.filter(|_| registered.is_none());
            if let Some(cached) = self.pipelines.get(shader)
                && cached.plan_wgsl.as_deref() == wgsl
            {
                return Ok(cached.handle.retained());
            }
            let pipeline = if let Some(msl) = registered {
                self.compile_pipeline(msl)?
            } else {
                let source = wgsl.ok_or_else(|| MetalError::MissingShader(shader.into()))?;
                self.compile_pipeline(&translate_wgsl_to_msl(source)?)?
            };
            self.pipelines.insert(
                shader.into(),
                CachedPipeline {
                    plan_wgsl: wgsl.map(str::to_owned),
                    handle: pipeline.retained(),
                },
            );
            Ok(pipeline)
        }

        fn create_tile_pipeline(&mut self, shader: &str) -> Result<Handle, MetalError> {
            if let Some(pipeline) = self.tile_pipelines.get(shader) {
                return Ok(pipeline.retained());
            }
            let source = self
                .tile_shaders
                .get(shader)
                .ok_or_else(|| MetalError::MissingTileShader(shader.into()))?;
            let pipeline = self.compile_pipeline(source)?;
            self.tile_pipelines
                .insert(shader.into(), pipeline.retained());
            Ok(pipeline)
        }

        fn compile_pipeline(&self, source: &str) -> Result<Handle, MetalError> {
            let source = CString::new(source.as_bytes())
                .map_err(|_| MetalError::Pipeline("MSL contains an interior NUL".into()))?;
            let mut error = vec![0_i8; 2048];
            let pipeline = Handle::new(unsafe {
                sys::mf_pipeline_create(
                    self.device.raw(),
                    source.as_ptr(),
                    source.as_bytes().len(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            })
            .ok_or_else(|| unsafe {
                MetalError::Pipeline(
                    CStr::from_ptr(error.as_ptr())
                        .to_string_lossy()
                        .into_owned(),
                )
            })?;
            Ok(pipeline)
        }
    }

    pub(crate) fn translate_wgsl_to_msl(source: &str) -> Result<String, MetalError> {
        let module = wgsl::parse_str(source)
            .map_err(|error| MetalError::Pipeline(format!("WGSL parse failed: {error}")))?;
        let module_info =
            valid::Validator::new(valid::ValidationFlags::all(), msl::supported_capabilities())
                .validate(&module)
                .map_err(|error| {
                    MetalError::Pipeline(format!("WGSL validation failed: {error}"))
                })?;

        let mut resources = msl::EntryPointResources::default();
        for binding in 0..7_u32 {
            let target = if binding == 2 {
                msl::BindTarget {
                    buffer: Some(2),
                    ..Default::default()
                }
            } else {
                msl::BindTarget {
                    texture: Some(binding as u8),
                    mutable: binding == 1,
                    ..Default::default()
                }
            };
            resources
                .resources
                .insert(naga::ResourceBinding { group: 0, binding }, target);
        }
        let mut options = msl::Options {
            lang_version: (2, 3),
            ..Default::default()
        };
        options.per_entry_point_map.insert("main".into(), resources);
        let pipeline = msl::PipelineOptions {
            entry_point: Some((naga::ShaderStage::Compute, "main".into())),
            ..Default::default()
        };
        msl::write_string(&module, &module_info, &options, &pipeline)
            .map(|(source, _)| source)
            .map_err(|error| {
                MetalError::Pipeline(format!("WGSL to MSL translation failed: {error}"))
            })
    }

    impl Backend for MetalBackend {
        type Error = MetalError;
        type Encoder = MetalEncoder;
        type Submission = MetalSubmission;

        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                dimensions: DIMS,
                formats: FORMATS,
                max_additional_sampled_resources: 4,
                supports_native_shaders: true,
            }
        }

        fn begin_frame(&mut self, frame: &FrameDesc) -> Result<Self::Encoder, Self::Error> {
            frame
                .validate()
                .map_err(|_| MetalError::UnsupportedTexture {
                    dimension: frame.image.dimension,
                    format: frame.image.format,
                })?;
            let command =
                Handle::new(unsafe { sys::mf_command_buffer_create(self.queue.raw()) })
                    .ok_or_else(|| MetalError::Bridge("command buffer creation failed".into()))?;
            Ok(MetalEncoder {
                command,
                resources: Resources {
                    textures: HashMap::new(),
                    descriptors: HashMap::new(),
                    uploads: Vec::new(),
                },
            })
        }

        fn execute_plan(
            &mut self,
            plan: &RenderPlan,
            encoder: &mut Self::Encoder,
        ) -> Result<(), Self::Error> {
            for resource in plan.textures() {
                encoder
                    .resources
                    .descriptors
                    .insert(resource.id, resource.desc);
                encoder
                    .resources
                    .textures
                    .insert(resource.id, self.create_texture(resource.desc)?);
            }
            for step in plan.steps() {
                match step {
                    PlanStep::TensorConversion { conversion, .. } => {
                        let operation = plan
                            .tensor_conversion_execution(conversion)
                            .map_err(|error| MetalError::Bridge(error.to_string()))?;
                        self.execute_tensor_conversion(&operation, encoder)?;
                    }
                    PlanStep::Pass { pass, .. } => match pass {
                        Pass::Upload { texture, data } => {
                            let desc = encoder
                                .resources
                                .descriptors
                                .get(texture)
                                .ok_or(MetalError::UnknownTexture(*texture))?;
                            let expected = desc
                                .extent
                                .element_count()
                                .and_then(|n| n.checked_mul(desc.format.bytes_per_texel()))
                                .ok_or(MetalError::UploadLength {
                                    expected: 0,
                                    actual: data.len(),
                                })?;
                            if data.len() != expected {
                                return Err(MetalError::UploadLength {
                                    expected,
                                    actual: data.len(),
                                });
                            }
                            let upload = Handle::new(unsafe {
                                sys::mf_buffer_create(self.device.raw(), data.len(), data.as_ptr())
                            })
                            .ok_or_else(|| {
                                MetalError::Bridge("upload buffer creation failed".into())
                            })?;
                            let destination = encoder
                                .resources
                                .textures
                                .get(texture)
                                .ok_or(MetalError::UnknownTexture(*texture))?;
                            if !unsafe {
                                sys::mf_blit_upload(
                                    encoder.command.raw(),
                                    upload.raw(),
                                    destination.raw(),
                                    desc.extent.width,
                                    desc.extent.height,
                                    desc.extent.depth,
                                    desc.format.bytes_per_texel(),
                                )
                            } {
                                return Err(MetalError::Bridge("upload encoding failed".into()));
                            }
                            encoder.resources.uploads.push(upload);
                        }
                        Pass::CopyTexture {
                            source,
                            destination,
                        } => {
                            let desc = encoder
                                .resources
                                .descriptors
                                .get(source)
                                .ok_or(MetalError::UnknownTexture(*source))?;
                            let source_texture = encoder
                                .resources
                                .textures
                                .get(source)
                                .ok_or(MetalError::UnknownTexture(*source))?;
                            let destination_texture =
                                encoder
                                    .resources
                                    .textures
                                    .get(destination)
                                    .ok_or(MetalError::UnknownTexture(*destination))?;
                            if !unsafe {
                                sys::mf_blit_copy(
                                    encoder.command.raw(),
                                    source_texture.raw(),
                                    destination_texture.raw(),
                                    desc.extent.width,
                                    desc.extent.height,
                                    desc.extent.depth,
                                )
                            } {
                                return Err(MetalError::Bridge(
                                    "texture copy encoding failed".into(),
                                ));
                            }
                        }
                        Pass::Compute(compute) => {
                            if compute.reads.is_empty()
                                || compute.reads.len() > 5
                                || compute.writes.len() != 1
                            {
                                return Err(MetalError::UnsupportedPass {
                                    label: compute.label.clone(),
                                });
                            }
                            let input = encoder
                                .resources
                                .descriptors
                                .get(&compute.reads[0])
                                .ok_or(MetalError::UnknownTexture(compute.reads[0]))?;
                            let output = encoder
                                .resources
                                .descriptors
                                .get(&compute.writes[0])
                                .ok_or(MetalError::UnknownTexture(compute.writes[0]))?;
                            if input.dimension != output.dimension || input.extent != output.extent
                            {
                                return Err(MetalError::UnsupportedPass {
                                    label: compute.label.clone(),
                                });
                            }
                            let pipeline = self.create_pipeline(
                                compute.shader.as_str(),
                                plan.shader_source(&compute.shader),
                            )?;
                            let command = Handle::new(unsafe {
                                sys::mf_compute_create(encoder.command.raw(), pipeline.raw())
                            })
                            .ok_or_else(|| {
                                MetalError::Bridge("compute encoder creation failed".into())
                            })?;
                            let primary = encoder
                                .resources
                                .textures
                                .get(&compute.reads[0])
                                .ok_or(MetalError::UnknownTexture(compute.reads[0]))?;
                            unsafe { sys::mf_compute_set_texture(command.raw(), 0, primary.raw()) };
                            for (index, id) in compute.reads.iter().skip(1).enumerate() {
                                let texture = encoder
                                    .resources
                                    .textures
                                    .get(id)
                                    .ok_or(MetalError::UnknownTexture(*id))?;
                                unsafe {
                                    sys::mf_compute_set_texture(
                                        command.raw(),
                                        3 + index,
                                        texture.raw(),
                                    )
                                };
                            }
                            let destination = encoder
                                .resources
                                .textures
                                .get(&compute.writes[0])
                                .ok_or(MetalError::UnknownTexture(compute.writes[0]))?;
                            unsafe {
                                sys::mf_compute_set_texture(command.raw(), 1, destination.raw())
                            };
                            if !compute.parameters.is_empty() {
                                unsafe {
                                    sys::mf_compute_set_bytes(
                                        command.raw(),
                                        2,
                                        compute.parameters.as_ptr(),
                                        compute.parameters.len(),
                                    )
                                };
                            }
                            unsafe {
                                sys::mf_compute_dispatch(
                                    command.raw(),
                                    compute.workgroups[0],
                                    compute.workgroups[1],
                                    compute.workgroups[2],
                                    1,
                                    1,
                                    1,
                                );
                                sys::mf_compute_end(command.raw());
                            }
                        }
                        Pass::BufferUpload { .. }
                        | Pass::BufferCompute(_)
                        | Pass::MixedCompute(_)
                        | Pass::ExternalInference(_) => {
                            return Err(MetalError::UnsupportedPass {
                                label: "storage-buffer or external inference passes are not implemented by the Metal bridge".into(),
                            });
                        }
                        Pass::IndirectBufferCompute(compute) => {
                            return Err(MetalError::UnsupportedPass {
                                label: compute.label.clone(),
                            });
                        }
                    },
                }
            }
            Ok(())
        }

        fn execute_tensor_conversion(
            &mut self,
            conversion: &TensorConversionExecution,
            _encoder: &mut Self::Encoder,
        ) -> Result<(), Self::Error> {
            Err(MetalError::UnsupportedTensorConversion {
                label: conversion.label.clone(),
                kind: conversion.kind,
            })
        }

        fn execute_tile_plan(
            &mut self,
            plan: &RenderPlan,
            tile_plan: &TileExecutionPlan,
            encoder: &mut Self::Encoder,
        ) -> Result<(), Self::Error> {
            for resource in plan.textures() {
                encoder
                    .resources
                    .descriptors
                    .insert(resource.id, resource.desc);
                encoder
                    .resources
                    .textures
                    .insert(resource.id, self.create_texture(resource.desc)?);
            }

            for pass in plan.passes() {
                match pass {
                    Pass::Upload { texture, data } => {
                        let desc = encoder
                            .resources
                            .descriptors
                            .get(texture)
                            .ok_or(MetalError::UnknownTexture(*texture))?;
                        let expected = desc
                            .extent
                            .element_count()
                            .and_then(|count| count.checked_mul(desc.format.bytes_per_texel()))
                            .ok_or(MetalError::UploadLength {
                                expected: 0,
                                actual: data.len(),
                            })?;
                        if data.len() != expected {
                            return Err(MetalError::UploadLength {
                                expected,
                                actual: data.len(),
                            });
                        }
                        let upload = Handle::new(unsafe {
                            sys::mf_buffer_create(self.device.raw(), data.len(), data.as_ptr())
                        })
                        .ok_or_else(|| {
                            MetalError::Bridge("tile upload buffer creation failed".into())
                        })?;
                        let destination = encoder
                            .resources
                            .textures
                            .get(texture)
                            .ok_or(MetalError::UnknownTexture(*texture))?;
                        if !unsafe {
                            sys::mf_blit_upload(
                                encoder.command.raw(),
                                upload.raw(),
                                destination.raw(),
                                desc.extent.width,
                                desc.extent.height,
                                desc.extent.depth,
                                desc.format.bytes_per_texel(),
                            )
                        } {
                            return Err(MetalError::Bridge("tile upload encoding failed".into()));
                        }
                        encoder.resources.uploads.push(upload);
                    }
                    Pass::Compute(_) => {}
                    Pass::CopyTexture { .. } => {
                        return Err(MetalError::UnsupportedPass {
                            label: "native texture copies are not supported in tiled execution"
                                .into(),
                        });
                    }
                    Pass::BufferUpload { .. }
                    | Pass::BufferCompute(_)
                    | Pass::MixedCompute(_)
                    | Pass::ExternalInference(_) => {
                        return Err(MetalError::UnsupportedPass {
                            label: "tiled Metal execution supports texture compute passes only"
                                .into(),
                        });
                    }
                    Pass::IndirectBufferCompute(compute) => {
                        return Err(MetalError::UnsupportedPass {
                            label: compute.label.clone(),
                        });
                    }
                }
            }

            for dispatch in tile_plan.dispatches() {
                let compute = match plan.passes().get(dispatch.pass_index()) {
                    Some(Pass::Compute(compute)) => compute,
                    _ => {
                        return Err(MetalError::UnsupportedTileExecution {
                            pass_index: dispatch.pass_index(),
                            label: format!("pass {}", dispatch.pass_index()),
                            reason: "tile dispatch does not reference a texture compute pass",
                        });
                    }
                };
                if compute.reads.len() != 1 || compute.writes.len() != 1 {
                    return Err(MetalError::UnsupportedTileExecution {
                        pass_index: dispatch.pass_index(),
                        label: compute.label.clone(),
                        reason: "Metal tile ABI supports exactly one input and one output texture",
                    });
                }
                let input_desc = encoder
                    .resources
                    .descriptors
                    .get(&compute.reads[0])
                    .ok_or(MetalError::UnknownTexture(compute.reads[0]))?;
                let output_desc = encoder
                    .resources
                    .descriptors
                    .get(&compute.writes[0])
                    .ok_or(MetalError::UnknownTexture(compute.writes[0]))?;
                if input_desc.dimension != ResourceDimension::D2
                    || output_desc.dimension != ResourceDimension::D2
                    || input_desc.extent != output_desc.extent
                {
                    return Err(MetalError::UnsupportedTileExecution {
                        pass_index: dispatch.pass_index(),
                        label: compute.label.clone(),
                        reason: "Metal tile ABI requires matching 2D input and output textures",
                    });
                }
                let pipeline = self.create_tile_pipeline(compute.shader.as_str())?;
                let command = Handle::new(unsafe {
                    sys::mf_compute_create(encoder.command.raw(), pipeline.raw())
                })
                .ok_or_else(|| MetalError::Bridge("tile compute encoder creation failed".into()))?;
                let input = encoder
                    .resources
                    .textures
                    .get(&compute.reads[0])
                    .ok_or(MetalError::UnknownTexture(compute.reads[0]))?;
                let output = encoder
                    .resources
                    .textures
                    .get(&compute.writes[0])
                    .ok_or(MetalError::UnknownTexture(compute.writes[0]))?;
                unsafe {
                    sys::mf_compute_set_texture(command.raw(), 0, input.raw());
                    sys::mf_compute_set_texture(command.raw(), 1, output.raw());
                    if !compute.parameters.is_empty() {
                        sys::mf_compute_set_bytes(
                            command.raw(),
                            2,
                            compute.parameters.as_ptr(),
                            compute.parameters.len(),
                        );
                    }
                    let uniforms = MetalTileUniforms::from_dispatch(*dispatch, input_desc.extent);
                    sys::mf_compute_set_bytes(
                        command.raw(),
                        3,
                        (&uniforms as *const MetalTileUniforms).cast(),
                        std::mem::size_of::<MetalTileUniforms>(),
                    );
                    let workgroup_size = match dispatch.compatibility() {
                        TilePassCompatibility::Pointwise { workgroup_size }
                        | TilePassCompatibility::HaloAware { workgroup_size, .. } => workgroup_size,
                    };
                    let workgroups = dispatch.workgroups();
                    sys::mf_compute_dispatch(
                        command.raw(),
                        workgroups[0],
                        workgroups[1],
                        workgroups[2],
                        workgroup_size[0],
                        workgroup_size[1],
                        workgroup_size[2],
                    );
                    sys::mf_compute_end(command.raw());
                }
            }
            Ok(())
        }

        fn submit(&mut self, encoder: Self::Encoder) -> Result<Self::Submission, Self::Error> {
            unsafe { sys::mf_command_buffer_commit(encoder.command.raw()) };
            Ok(MetalSubmission {
                command: encoder.command,
                resources: encoder.resources,
            })
        }

        fn poll_submission(
            &mut self,
            submission: &mut Self::Submission,
        ) -> Result<SubmissionStatus, Self::Error> {
            Ok(
                if unsafe { sys::mf_command_buffer_status(submission.command.raw()) } == 4 {
                    SubmissionStatus::Ready
                } else {
                    SubmissionStatus::Pending
                },
            )
        }
    }
}

#[cfg(target_os = "macos")]
pub use native::{MetalBackend, MetalEncoder, MetalError, MetalSubmission};

#[cfg(not(target_os = "macos"))]
mod unsupported {
    use std::{error::Error, fmt};
    /// Native Metal is available only on macOS.
    pub struct MetalBackend;
    /// Error returned when native Metal is requested on another platform.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct MetalError;
    impl fmt::Display for MetalError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("native Metal is available only on macOS")
        }
    }
    impl Error for MetalError {}
    impl MetalBackend {
        /// Fails on non-macOS targets.
        pub fn new() -> Result<Self, MetalError> {
            Err(MetalError)
        }
    }
}
#[cfg(not(target_os = "macos"))]
pub use unsupported::{MetalBackend, MetalError};

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use fluxen_core::{
        AlphaMode, BorderPolicy, ColorMetadata, ColorSpace, Extent, FrameDesc, PixelFormat,
        ResourceDimension, Roi, TextureDesc, TextureUsage, TileGrid, TileShape, Timestamp,
    };
    use fluxen_gpu::{Backend, ComputePass, Executor, RenderGraph, ShaderId, SubmissionStatus};

    fn test_backend() -> Option<MetalBackend> {
        match MetalBackend::new() {
            Ok(backend) => Some(backend),
            Err(error @ MetalError::DeviceUnavailable)
                if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") =>
            {
                eprintln!(
                    "skipping {} without an adapter: {error}",
                    std::thread::current().name().unwrap_or("GPU test")
                );
                None
            }
            Err(error) => panic!("GPU backend setup failed: {error}"),
        }
    }

    #[test]
    fn tile_uniforms_have_stable_native_abi_size() {
        assert_eq!(std::mem::size_of::<crate::native::MetalTileUniforms>(), 96);
    }

    #[test]
    fn indirect_buffer_compute_returns_typed_unsupported_pass_error() {
        use fluxen_core::AlphaMode;
        use fluxen_gpu::{
            Access, BufferBinding, BufferDesc, BufferUsage, IndirectBufferComputePass,
            IndirectDispatch,
        };

        let Some(mut backend) = test_backend() else {
            return;
        };
        let label = "indirect storage buffer is unsupported on Metal";
        let mut graph = RenderGraph::new();
        let arguments = graph
            .import_buffer(BufferDesc::new(12, BufferUsage::INDIRECT))
            .unwrap();
        let output = graph.create_buffer(BufferDesc::storage(16)).unwrap();
        graph
            .add_indirect_buffer_compute_pass(IndirectBufferComputePass {
                label: label.into(),
                shader: ShaderId::new("test.metal_unsupported_indirect"),
                reads: Vec::new(),
                writes: vec![output],
                bindings: vec![BufferBinding::storage(0, output, Access::Write)],
                dispatch: IndirectDispatch {
                    buffer: arguments,
                    offset: 0,
                },
                parameters: Vec::new(),
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        assert_eq!(
            plan.passes().len(),
            1,
            "plan must contain only the indirect pass"
        );

        let frame = FrameDesc {
            image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Straight,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        let mut encoder = backend.begin_frame(&frame).unwrap();
        let error = backend.execute_plan(&plan, &mut encoder).unwrap_err();
        assert!(
            matches!(&error, MetalError::UnsupportedPass { label: error_label } if error_label == label),
            "Metal must return UnsupportedPass with the original label, got {error:?}"
        );
    }

    #[test]
    fn objective_cxx_bridge_executes_native_copy() {
        let Some(backend) = test_backend() else {
            return;
        };
        let capabilities = backend.capabilities();
        assert!(capabilities.supports_dimension(ResourceDimension::D2));
        assert!(capabilities.supports_dimension(ResourceDimension::D3));
        assert!(capabilities.supports_format(PixelFormat::Rgba32Float));
        assert_eq!(capabilities.max_additional_sampled_resources, 4);
        let descriptor =
            TextureDesc::rgba8_2d(2, 2, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
        let input_data = [12_u8, 34, 56, 255].repeat(4);
        let mut executor = Executor::new(backend);
        for (name, order, expected) in [
            ("test.copy", "rgba", [12, 34, 56, 255]),
            ("test.copy", "bgra", [56, 34, 12, 255]),
            ("test.distinct", "bgra", [56, 34, 12, 255]),
            ("test.copy", "rgba", [12, 34, 56, 255]),
        ] {
            let mut graph = RenderGraph::new();
            let input = graph.import_texture(descriptor).unwrap();
            graph.add_upload(input, input_data.clone()).unwrap();
            let output = graph
                .create_texture(TextureDesc::rgba8_2d(
                    2,
                    2,
                    TextureUsage::SAMPLED | TextureUsage::STORAGE,
                ))
                .unwrap();
            graph
                .register_wgsl(
                    ShaderId::new(name),
                    r#"
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let coordinate = vec2<i32>(id.xy);
    textureStore(output_texture, coordinate, textureLoad(input_texture, coordinate, 0).SWIZZLE);
}
"#
                    .replace("SWIZZLE", order),
                )
                .unwrap();
            graph
                .add_compute_pass(ComputePass {
                    label: "native copy".into(),
                    shader: ShaderId::new(name),
                    reads: vec![input],
                    writes: vec![output],
                    workgroups: [2, 2, 1],
                    parameters: vec![],
                })
                .unwrap();
            let plan = graph.finish().unwrap();
            let frame = FrameDesc {
                image: descriptor,
                color: ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Straight,
                },
                timestamp: Timestamp(0.0),
                index: 0,
            };
            let mut submission = executor.execute(&frame, &plan).unwrap();
            while executor.poll_submission(&mut submission).unwrap() == SubmissionStatus::Pending {
                std::thread::yield_now();
            }
            assert_eq!(
                executor
                    .backend()
                    .readback_rgba8(&submission, output, 2, 2)
                    .unwrap(),
                expected.repeat(4),
                "shader {name}, channel order {order}"
            );
        }
    }

    #[test]
    fn native_scalar_texture_copy_matches_cpu_bytes_on_tiny_and_non_aligned_extents() {
        for format in [PixelFormat::R16Float, PixelFormat::R32Float] {
            let Some(capability_backend) = test_backend() else {
                return;
            };
            assert!(
                capability_backend.capabilities().supports_format(format),
                "native Metal backend must advertise {format:?}"
            );

            for (width, height) in [(1, 1), (17, 9)] {
                let expected = match format {
                    PixelFormat::R16Float => (0..width * height)
                        .flat_map(|index| {
                            let values = [0x0000_u16, 0x3c00, 0xc000, 0x4300, 0xbc00];
                            values[index as usize % values.len()].to_le_bytes()
                        })
                        .collect::<Vec<_>>(),
                    PixelFormat::R32Float => (0..width * height)
                        .flat_map(|index| {
                            let values = [0.0_f32, 1.0, -2.0, 3.5, -1.0];
                            values[index as usize % values.len()].to_le_bytes()
                        })
                        .collect::<Vec<_>>(),
                    _ => unreachable!(),
                };
                let descriptor = TextureDesc {
                    dimension: ResourceDimension::D2,
                    extent: Extent::new_2d(width, height),
                    format,
                    usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
                    mip_levels: 1,
                    array_layers: 1,
                };
                let mut graph = RenderGraph::new();
                let source = graph.import_texture(descriptor).unwrap();
                graph.add_upload(source, expected.clone()).unwrap();
                let copied = graph.create_texture(descriptor).unwrap();
                graph.add_texture_copy(source, copied).unwrap();
                let plan = graph.finish().unwrap();
                let frame = FrameDesc {
                    image: descriptor,
                    color: ColorMetadata {
                        color_space: ColorSpace::Linear,
                        alpha_mode: AlphaMode::Opaque,
                    },
                    timestamp: Timestamp(0.0),
                    index: 0,
                };

                let backend = MetalBackend::new().unwrap();
                let mut executor = Executor::new(backend);
                let mut submission = executor.execute(&frame, &plan).unwrap();
                while executor.poll_submission(&mut submission).unwrap()
                    == SubmissionStatus::Pending
                {
                    std::thread::yield_now();
                }
                assert_eq!(
                    executor.backend().readback(&submission, source).unwrap(),
                    expected,
                    "native Metal upload changed {format:?} source samples at {width}x{height}"
                );
                assert_eq!(
                    executor.backend().readback(&submission, copied).unwrap(),
                    expected,
                    "native Metal copy changed {format:?} samples at {width}x{height}"
                );
            }
        }
    }

    #[test]
    fn native_readback_uses_backend_blit_without_logical_copy_source_usage() {
        let descriptor =
            TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
        let mut graph = RenderGraph::new();
        let texture = graph.import_texture(descriptor).unwrap();
        graph.add_upload(texture, vec![0, 0, 0, 255]).unwrap();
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
        let mut executor = Executor::new(MetalBackend::new().unwrap());
        let submission = executor.execute(&frame, &plan).unwrap();

        assert_eq!(
            executor.backend().readback(&submission, texture).unwrap(),
            [0, 0, 0, 255]
        );
    }

    #[test]
    fn native_tile_execution_matches_cpu_copy_reference_on_partial_tiles() {
        let Some(mut backend) = test_backend() else {
            return;
        };
        let descriptor =
            TextureDesc::rgba8_2d(5, 3, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
        let output_descriptor = TextureDesc::rgba8_2d(
            5,
            3,
            TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
        );
        let input_data = (0..(5 * 3 * 4))
            .map(|value| value as u8)
            .collect::<Vec<_>>();
        let shader = ShaderId::new("motionforge.tileable.pointwise.copy");
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(descriptor).unwrap();
        graph.add_upload(input, input_data.clone()).unwrap();
        let output = graph.create_texture(output_descriptor).unwrap();
        graph
            .register_wgsl(
                shader.clone(),
                r#"
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    textureStore(output_texture, vec2<i32>(id.xy), textureLoad(input_texture, vec2<i32>(id.xy), 0));
}
"#,
            )
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "native tiled copy".into(),
                shader: shader.clone(),
                reads: vec![input],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![],
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        let grid = TileGrid::new(Extent::new_2d(5, 3), TileShape::new(2, 2, 0).unwrap()).unwrap();
        let tile_plan = plan
            .lower_tiles_with_border(
                output,
                grid,
                Roi::new(0, 0, 5, 3).unwrap(),
                BorderPolicy::Clamp,
            )
            .unwrap();
        backend.register_tile_msl(
            shader.as_str(),
            r#"
#include <metal_stdlib>
using namespace metal;

struct MotionForgeTile {
    uint4 core;
    uint4 source;
    uint4 padding;
    uint4 image_and_policy;
    uint4 halo;
    float4 border_color;
};

kernel void motionforge_main(
    texture2d<float, access::read> input_texture [[texture(0)]],
    texture2d<float, access::write> output_texture [[texture(1)]],
    constant MotionForgeTile& tile [[buffer(3)]],
    uint2 id [[thread_position_in_grid]]) {
    if (id.x >= tile.core.z || id.y >= tile.core.w) return;
    uint2 coordinate = uint2(tile.core.x + id.x, tile.core.y + id.y);
    output_texture.write(input_texture.read(coordinate), coordinate);
}
"#,
        );
        let frame = FrameDesc {
            image: descriptor,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Straight,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        let mut executor = Executor::new(backend);
        let (mut submission, report) = executor
            .execute_tiles(&frame, &plan, &tile_plan)
            .expect("native Metal tile dispatch must execute");
        assert_eq!(
            report.tiling.dispatched_tiles,
            fluxen_gpu::ReportValue::Available(6)
        );
        while executor.poll_submission(&mut submission).unwrap() == SubmissionStatus::Pending {
            std::thread::yield_now();
        }
        assert_eq!(
            executor
                .backend()
                .readback_rgba8(&submission, output, 5, 3)
                .unwrap(),
            input_data,
            "tiled Metal copy must match the independent CPU copy reference"
        );
    }

    #[test]
    fn native_halo_tile_execution_matches_cpu_reference_on_edge_tiles() {
        let Some(mut backend) = test_backend() else {
            return;
        };
        let descriptor =
            TextureDesc::rgba8_2d(5, 3, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
        let output_descriptor = TextureDesc::rgba8_2d(
            5,
            3,
            TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
        );
        let input_data = (0..(5 * 3 * 4))
            .map(|value| value as u8)
            .collect::<Vec<_>>();
        let shader = ShaderId::new("motionforge.tileable.halo1.box3");
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(descriptor).unwrap();
        graph.add_upload(input, input_data.clone()).unwrap();
        let output = graph.create_texture(output_descriptor).unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "native halo blur".into(),
                shader: shader.clone(),
                reads: vec![input],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![],
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        let grid = TileGrid::new(Extent::new_2d(5, 3), TileShape::new(2, 2, 1).unwrap()).unwrap();
        let tile_plan = plan
            .lower_tiles_with_border(
                output,
                grid,
                Roi::new(0, 0, 5, 3).unwrap(),
                BorderPolicy::Clamp,
            )
            .unwrap();
        backend.register_tile_msl(
            shader.as_str(),
            r#"
#include <metal_stdlib>
using namespace metal;

struct MotionForgeTile {
    uint4 core;
    uint4 source;
    uint4 padding;
    uint4 image_and_policy;
    uint4 halo;
    float4 border_color;
};

uint clamp_coordinate(int coordinate, uint extent) {
    return uint(clamp(coordinate, 0, int(extent) - 1));
}

kernel void motionforge_main(
    texture2d<float, access::read> input_texture [[texture(0)]],
    texture2d<float, access::write> output_texture [[texture(1)]],
    constant MotionForgeTile& tile [[buffer(3)]],
    uint2 id [[thread_position_in_grid]]) {
    if (id.x >= tile.core.z || id.y >= tile.core.w) return;
    const int2 coordinate = int2(tile.core.xy + id);
    float4 sum = float4(0.0);
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            uint2 sample_coordinate = uint2(
                clamp_coordinate(coordinate.x + x, tile.image_and_policy.x),
                clamp_coordinate(coordinate.y + y, tile.image_and_policy.y));
            sum += input_texture.read(sample_coordinate);
        }
    }
    output_texture.write(sum / 9.0, uint2(coordinate));
}
"#,
        );
        let frame = FrameDesc {
            image: descriptor,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Straight,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        let mut executor = Executor::new(backend);
        let (mut submission, report) = executor
            .execute_tiles(&frame, &plan, &tile_plan)
            .expect("native Metal halo dispatch must execute");
        assert_eq!(
            report.tiling.dispatched_tiles,
            fluxen_gpu::ReportValue::Available(6)
        );
        while executor.poll_submission(&mut submission).unwrap() == SubmissionStatus::Pending {
            std::thread::yield_now();
        }
        let actual = executor
            .backend()
            .readback_rgba8(&submission, output, 5, 3)
            .unwrap();
        let mut expected = vec![0_u8; input_data.len()];
        for y in 0..3_i32 {
            for x in 0..5_i32 {
                for channel in 0..4 {
                    let mut sum = 0_u32;
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let sx = (x + dx).clamp(0, 4) as usize;
                            let sy = (y + dy).clamp(0, 2) as usize;
                            sum += u32::from(input_data[(sy * 5 + sx) * 4 + channel]);
                        }
                    }
                    expected[(y as usize * 5 + x as usize) * 4 + channel] =
                        (sum as f32 / 9.0).round() as u8;
                }
            }
        }
        assert_eq!(
            actual, expected,
            "tiled Metal blur must match the CPU reference"
        );
    }

    #[test]
    fn native_tile_execution_rejects_missing_dedicated_shader() {
        let Some(backend) = test_backend() else {
            return;
        };
        let descriptor = TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED | TextureUsage::STORAGE);
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(descriptor).unwrap();
        let output = graph.create_texture(descriptor).unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "missing tile shader".into(),
                shader: ShaderId::new("motionforge.tileable.pointwise.missing"),
                reads: vec![input],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![],
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        let tile_plan = plan
            .lower_tiles(
                output,
                TileGrid::new(Extent::new_2d(1, 1), TileShape::new(1, 1, 0).unwrap()).unwrap(),
                Roi::new(0, 0, 1, 1).unwrap(),
            )
            .unwrap();
        let frame = FrameDesc {
            image: descriptor,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Straight,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        let mut executor = Executor::new(backend);
        let error = match executor.execute_tiles(&frame, &plan, &tile_plan) {
            Ok(_) => panic!("unregistered tile shader must not fall back to full-frame MSL"),
            Err(error) => error,
        };
        assert!(matches!(
            error,
            fluxen_gpu::TileExecutionError::Backend(MetalError::MissingTileShader(shader))
                if shader == "motionforge.tileable.pointwise.missing"
        ));
    }

    #[test]
    fn production_shader_assets_translate_to_msl() {
        let sources = [
            ("temporal_blend", fluxen_algorithms::TEMPORAL_BLEND_WGSL),
            ("blend", fluxen_algorithms::BLEND_WGSL),
            ("color_conversion", fluxen_algorithms::COLOR_CONVERSION_WGSL),
            ("levels", fluxen_algorithms::LEVELS_WGSL),
            ("exposure", fluxen_algorithms::EXPOSURE_WGSL),
            (
                "brightness_contrast",
                fluxen_algorithms::BRIGHTNESS_CONTRAST_WGSL,
            ),
            ("gamma", fluxen_algorithms::GAMMA_WGSL),
            ("white_balance", fluxen_algorithms::WHITE_BALANCE_WGSL),
            ("lift_gamma_gain", fluxen_algorithms::LIFT_GAMMA_GAIN_WGSL),
            ("saturation", fluxen_algorithms::SATURATION_WGSL),
            ("vibrance", fluxen_algorithms::VIBRANCE_WGSL),
            ("hue_rotate", fluxen_algorithms::HUE_ROTATE_WGSL),
            ("color_grade", fluxen_algorithms::COLOR_GRADE_WGSL),
            (
                "color_grade_chain",
                fluxen_algorithms::COLOR_GRADE_CHAIN_WGSL,
            ),
            ("rolling_shutter", fluxen_algorithms::ROLLING_SHUTTER_WGSL),
            ("sharpen", fluxen_algorithms::SHARPEN_WGSL),
            ("color_grade_lut", fluxen_algorithms::COLOR_GRADE_LUT_WGSL),
            ("lut3d", fluxen_algorithms::LUT3D_WGSL),
            ("warp_affine", fluxen_algorithms::WARP_AFFINE_WGSL),
            ("warp_projective", fluxen_algorithms::WARP_PROJECTIVE_WGSL),
            (
                "warp_bilinear_translation",
                fluxen_algorithms::WARP_BILINEAR_TRANSLATION_WGSL,
            ),
            ("warp_translation", fluxen_algorithms::WARP_TRANSLATION_WGSL),
            ("sobel", fluxen_algorithms::SOBEL_WGSL),
            (
                "gaussian_horizontal",
                fluxen_algorithms::GAUSSIAN_HORIZONTAL_WGSL,
            ),
            (
                "gaussian_vertical",
                fluxen_algorithms::GAUSSIAN_VERTICAL_WGSL,
            ),
            ("fft_stage", fluxen_algorithms::FFT_STAGE_WGSL),
            ("fft_bit_reverse", fluxen_algorithms::FFT_BIT_REVERSE_WGSL),
            (
                "phase_correlation_luma",
                fluxen_algorithms::PHASE_CORRELATION_LUMA_WGSL,
            ),
            (
                "phase_correlation_cross_power",
                fluxen_algorithms::PHASE_CORRELATION_CROSS_POWER_WGSL,
            ),
            (
                "dense_optical_flow",
                fluxen_algorithms::DENSE_OPTICAL_FLOW_WGSL,
            ),
            ("lens_flare", fluxen_algorithms::LENS_FLARE_WGSL),
            (
                "lens_flare_occluded",
                fluxen_algorithms::LENS_FLARE_OCCLUDED_WGSL,
            ),
            ("lens_flare_multi", fluxen_algorithms::LENS_FLARE_MULTI_WGSL),
            (
                "lens_flare_multi_occluded",
                fluxen_algorithms::LENS_FLARE_MULTI_OCCLUDED_WGSL,
            ),
            (
                "lens_flare_multi_confidence",
                fluxen_algorithms::LENS_FLARE_MULTI_CONFIDENCE_WGSL,
            ),
            ("luminance_source", fluxen_algorithms::LUMINANCE_SOURCE_WGSL),
            (
                "luminance_source_reduction",
                fluxen_algorithms::LUMINANCE_SOURCE_REDUCTION_WGSL,
            ),
        ];

        for (name, source) in sources {
            let translated = native::translate_wgsl_to_msl(source)
                .unwrap_or_else(|error| panic!("MSL translation failed for {name}: {error}"));
            assert!(
                translated.contains("kernel"),
                "translated shader {name} has no Metal compute entry point"
            );
        }
    }
}
