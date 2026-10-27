use std::{
    collections::HashMap,
    error::Error,
    ffi::{CStr, CString},
    fmt, ptr, slice,
};

#[cfg(target_os = "macos")]
mod native {
    use super::*;
    use motionforge_core::{FrameDesc, PixelFormat, ResourceDimension, TextureDesc};
    use motionforge_gpu::{
        Backend, BackendCapabilities, Pass, RenderPlan, SubmissionStatus, TextureId,
    };
    use motionforge_metal_sys as sys;
    use naga::{back::msl, front::wgsl, valid};

    const DIMS: &[ResourceDimension] = &[ResourceDimension::D2, ResourceDimension::D3];
    const FORMATS: &[PixelFormat] = &[
        PixelFormat::Rgba8,
        PixelFormat::Rgba16,
        PixelFormat::Rgba16Float,
        PixelFormat::Rgba32Float,
    ];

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

    /// Errors returned by the native Metal backend.
    #[derive(Debug)]
    pub enum MetalError {
        /// No system Metal device exists.
        DeviceUnavailable,
        /// A resource is outside Metal's advertised capabilities.
        UnsupportedTexture {
            dimension: ResourceDimension,
            format: PixelFormat,
        },
        /// A graph pass cannot be represented by the backend.
        UnsupportedPass { label: String },
        /// No MSL source was registered for a shader ID.
        MissingShader(String),
        /// Metal rejected a shader or pipeline.
        Pipeline(String),
        /// A graph texture is unknown.
        UnknownTexture(TextureId),
        /// Upload bytes do not match the texture descriptor.
        UploadLength { expected: usize, actual: usize },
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

    /// Native Metal backend using the Objective-C++ bridge.
    pub struct MetalBackend {
        device: Handle,
        queue: Handle,
        shaders: HashMap<String, String>,
        pipelines: HashMap<String, Handle>,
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
                pipelines: HashMap::new(),
            })
        }

        /// Registers MSL source for a logical shader identifier.
        pub fn register_msl(&mut self, shader: impl Into<String>, source: impl Into<String>) {
            self.shaders.insert(shader.into(), source.into());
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
                )
            })
            .ok_or_else(|| MetalError::Bridge("texture creation failed".into()))
        }

        fn create_pipeline(
            &mut self,
            shader: &str,
            plan_source: Option<&str>,
        ) -> Result<Handle, MetalError> {
            if let Some(pipeline) = self.pipelines.get(shader) {
                return Ok(pipeline.retained());
            }
            let source = self
                .shaders
                .get(shader)
                .map(String::as_str)
                .or(plan_source)
                .ok_or_else(|| MetalError::MissingShader(shader.into()))?;
            let source = if self.shaders.contains_key(shader) {
                source.to_owned()
            } else {
                translate_wgsl_to_msl(source)?
            };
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
            let cached = pipeline.retained();
            self.pipelines.insert(shader.into(), pipeline);
            Ok(cached)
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
                        if input.dimension != output.dimension || input.extent != output.extent {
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
                                sys::mf_compute_set_texture(command.raw(), 3 + index, texture.raw())
                            };
                        }
                        let destination = encoder
                            .resources
                            .textures
                            .get(&compute.writes[0])
                            .ok_or(MetalError::UnknownTexture(compute.writes[0]))?;
                        unsafe { sys::mf_compute_set_texture(command.raw(), 1, destination.raw()) };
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
    use motionforge_core::{
        AlphaMode, ColorMetadata, ColorSpace, FrameDesc, PixelFormat, ResourceDimension,
        TextureDesc, TextureUsage, Timestamp,
    };
    use motionforge_gpu::{
        Backend, ComputePass, Executor, RenderGraph, ShaderId, SubmissionStatus,
    };

    #[test]
    fn objective_cxx_bridge_executes_native_copy() {
        let backend = match MetalBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping native Metal validation: {error}");
                return;
            }
        };
        let capabilities = backend.capabilities();
        assert!(capabilities.supports_dimension(ResourceDimension::D2));
        assert!(capabilities.supports_dimension(ResourceDimension::D3));
        assert!(capabilities.supports_format(PixelFormat::Rgba32Float));
        assert_eq!(capabilities.max_additional_sampled_resources, 4);
        let descriptor =
            TextureDesc::rgba8_2d(2, 2, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
        let input_data = [12_u8, 34, 56, 255].repeat(4);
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
                ShaderId::new("test.copy"),
                r#"
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let coordinate = vec2<i32>(id.xy);
    textureStore(output_texture, coordinate, textureLoad(input_texture, coordinate, 0));
}
"#,
            )
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "native copy".into(),
                shader: ShaderId::new("test.copy"),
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
        let mut executor = Executor::new(backend);
        let mut submission = executor.execute(&frame, &plan).unwrap();
        while executor.poll_submission(&mut submission).unwrap() == SubmissionStatus::Pending {
            std::thread::yield_now();
        }
        assert_eq!(
            executor
                .backend()
                .readback_rgba8(&submission, output, 2, 2)
                .unwrap(),
            input_data
        );
    }

    #[test]
    fn production_shader_assets_translate_to_msl() {
        let sources = [
            (
                "temporal_blend",
                motionforge_algorithms::TEMPORAL_BLEND_WGSL,
            ),
            ("blend", motionforge_algorithms::BLEND_WGSL),
            (
                "color_conversion",
                motionforge_algorithms::COLOR_CONVERSION_WGSL,
            ),
            ("levels", motionforge_algorithms::LEVELS_WGSL),
            ("exposure", motionforge_algorithms::EXPOSURE_WGSL),
            (
                "brightness_contrast",
                motionforge_algorithms::BRIGHTNESS_CONTRAST_WGSL,
            ),
            ("gamma", motionforge_algorithms::GAMMA_WGSL),
            ("white_balance", motionforge_algorithms::WHITE_BALANCE_WGSL),
            (
                "lift_gamma_gain",
                motionforge_algorithms::LIFT_GAMMA_GAIN_WGSL,
            ),
            ("saturation", motionforge_algorithms::SATURATION_WGSL),
            ("vibrance", motionforge_algorithms::VIBRANCE_WGSL),
            ("hue_rotate", motionforge_algorithms::HUE_ROTATE_WGSL),
            ("color_grade", motionforge_algorithms::COLOR_GRADE_WGSL),
            (
                "color_grade_lut",
                motionforge_algorithms::COLOR_GRADE_LUT_WGSL,
            ),
            ("lut3d", motionforge_algorithms::LUT3D_WGSL),
            ("warp_affine", motionforge_algorithms::WARP_AFFINE_WGSL),
            (
                "warp_projective",
                motionforge_algorithms::WARP_PROJECTIVE_WGSL,
            ),
            (
                "warp_bilinear_translation",
                motionforge_algorithms::WARP_BILINEAR_TRANSLATION_WGSL,
            ),
            (
                "warp_translation",
                motionforge_algorithms::WARP_TRANSLATION_WGSL,
            ),
            ("sobel", motionforge_algorithms::SOBEL_WGSL),
            (
                "gaussian_horizontal",
                motionforge_algorithms::GAUSSIAN_HORIZONTAL_WGSL,
            ),
            (
                "gaussian_vertical",
                motionforge_algorithms::GAUSSIAN_VERTICAL_WGSL,
            ),
            ("fft_stage", motionforge_algorithms::FFT_STAGE_WGSL),
            (
                "fft_bit_reverse",
                motionforge_algorithms::FFT_BIT_REVERSE_WGSL,
            ),
            (
                "phase_correlation_luma",
                motionforge_algorithms::PHASE_CORRELATION_LUMA_WGSL,
            ),
            (
                "phase_correlation_cross_power",
                motionforge_algorithms::PHASE_CORRELATION_CROSS_POWER_WGSL,
            ),
            (
                "dense_optical_flow",
                motionforge_algorithms::DENSE_OPTICAL_FLOW_WGSL,
            ),
            ("lens_flare", motionforge_algorithms::LENS_FLARE_WGSL),
            (
                "lens_flare_occluded",
                motionforge_algorithms::LENS_FLARE_OCCLUDED_WGSL,
            ),
            (
                "lens_flare_multi",
                motionforge_algorithms::LENS_FLARE_MULTI_WGSL,
            ),
            (
                "lens_flare_multi_occluded",
                motionforge_algorithms::LENS_FLARE_MULTI_OCCLUDED_WGSL,
            ),
            (
                "lens_flare_multi_confidence",
                motionforge_algorithms::LENS_FLARE_MULTI_CONFIDENCE_WGSL,
            ),
            (
                "luminance_source",
                motionforge_algorithms::LUMINANCE_SOURCE_WGSL,
            ),
            (
                "luminance_source_reduction",
                motionforge_algorithms::LUMINANCE_SOURCE_REDUCTION_WGSL,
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
