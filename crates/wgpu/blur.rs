use crate::{GraphicsContext, GraphicsContextError};
use motionforge_algorithms::{
    BlurError, GAUSSIAN_HORIZONTAL_WGSL, GAUSSIAN_VERTICAL_WGSL, GaussianBlur,
};
use std::{error::Error, fmt, sync::mpsc};

const WORKGROUP_SIZE: [u32; 2] = [16, 16];
const PARAMETER_BYTES: usize = 4 * 4 + 64 * 4;

/// A wgpu implementation of the separable Gaussian blur vertical slice.
pub struct GaussianBlurRunner {
    context: GraphicsContext,
    bind_group_layout: wgpu::BindGroupLayout,
    horizontal: wgpu::ComputePipeline,
    vertical: wgpu::ComputePipeline,
}

impl GaussianBlurRunner {
    /// Creates a headless wgpu blur runner with both compute pipelines compiled once.
    pub fn new() -> Result<Self, GpuBlurError> {
        let context = GraphicsContext::new().map_err(GpuBlurError::Context)?;
        let device = context.device();
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("motionforge.blur.bindings"),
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
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("motionforge.blur.pipeline-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let horizontal_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("motionforge.blur.horizontal"),
            source: wgpu::ShaderSource::Wgsl(GAUSSIAN_HORIZONTAL_WGSL.into()),
        });
        let vertical_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("motionforge.blur.vertical"),
            source: wgpu::ShaderSource::Wgsl(GAUSSIAN_VERTICAL_WGSL.into()),
        });
        let horizontal = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("motionforge.blur.horizontal"),
            layout: Some(&pipeline_layout),
            module: &horizontal_module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let vertical = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("motionforge.blur.vertical"),
            layout: Some(&pipeline_layout),
            module: &vertical_module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(Self {
            context,
            bind_group_layout,
            horizontal,
            vertical,
        })
    }

    /// Returns the adapter selected for this runner.
    pub fn adapter(&self) -> &wgpu::Adapter {
        self.context.adapter()
    }

    /// Executes horizontal and vertical blur in one submission and returns packed RGBA8 data.
    pub fn run_rgba8(
        &mut self,
        input: &[u8],
        width: u32,
        height: u32,
        config: GaussianBlur,
    ) -> Result<Vec<u8>, GpuBlurError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(GpuBlurError::ImageTooLarge)?;
        if input.len() != expected {
            return Err(GpuBlurError::InputLength {
                expected,
                actual: input.len(),
            });
        }

        let device = self.context.device();
        let queue = self.context.queue();
        let texture_size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let input_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("motionforge.blur.input"),
            size: texture_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let intermediate_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("motionforge.blur.intermediate"),
            size: texture_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let output_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("motionforge.blur.output"),
            size: texture_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &input_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            input,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            texture_size,
        );

        let parameters = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("motionforge.blur.parameters"),
            size: PARAMETER_BYTES as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut parameter_bytes = vec![0_u8; PARAMETER_BYTES];
        parameter_bytes[0..4].copy_from_slice(&width.to_ne_bytes());
        parameter_bytes[4..8].copy_from_slice(&height.to_ne_bytes());
        parameter_bytes[8..12].copy_from_slice(&config.radius.to_ne_bytes());
        for (index, weight) in config.weights().into_iter().enumerate() {
            let start = 16 + index * 4;
            parameter_bytes[start..start + 4].copy_from_slice(&weight.to_ne_bytes());
        }
        queue.write_buffer(&parameters, 0, &parameter_bytes);

        let input_view = input_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let intermediate_view =
            intermediate_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let output_view = output_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let horizontal_bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("motionforge.blur.horizontal.bindings"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&input_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&intermediate_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: parameters.as_entire_binding(),
                },
            ],
        });
        let vertical_bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("motionforge.blur.vertical.bindings"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&intermediate_view),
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

        let padded_bytes_per_row = (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("motionforge.blur.readback"),
            size: padded_bytes_per_row as u64 * height as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("motionforge.blur.encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("motionforge.blur.horizontal.pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.horizontal);
            pass.set_bind_group(0, &horizontal_bindings, &[]);
            pass.dispatch_workgroups(
                width.div_ceil(WORKGROUP_SIZE[0]),
                height.div_ceil(WORKGROUP_SIZE[1]),
                1,
            );
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("motionforge.blur.vertical.pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.vertical);
            pass.set_bind_group(0, &vertical_bindings, &[]);
            pass.dispatch_workgroups(
                width.div_ceil(WORKGROUP_SIZE[0]),
                height.div_ceil(WORKGROUP_SIZE[1]),
                1,
            );
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &output_texture,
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
            texture_size,
        );

        let submission = queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        let (sender, receiver) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|error| GpuBlurError::Poll(error.to_string()))?;
        receiver
            .recv()
            .map_err(|error| GpuBlurError::Map(error.to_string()))?
            .map_err(|error| GpuBlurError::Map(error.to_string()))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|error| GpuBlurError::Map(error.to_string()))?;
        let mut output = vec![0_u8; expected];
        for row in 0..height as usize {
            let source_start = row * padded_bytes_per_row as usize;
            let target_start = row * width as usize * 4;
            output[target_start..target_start + width as usize * 4]
                .copy_from_slice(&mapped[source_start..source_start + width as usize * 4]);
        }
        drop(mapped);
        readback.unmap();
        Ok(output)
    }
}

/// Errors returned by the wgpu blur runner.
#[derive(Debug)]
pub enum GpuBlurError {
    /// The wgpu context could not be created.
    Context(GraphicsContextError),
    /// The image dimensions overflowed a host allocation size.
    ImageTooLarge,
    /// The input does not match the declared image dimensions.
    InputLength { expected: usize, actual: usize },
    /// Mapping the readback buffer failed.
    Map(String),
    /// Polling the device failed.
    Poll(String),
    /// The algorithm configuration is invalid.
    Blur(BlurError),
}

impl From<BlurError> for GpuBlurError {
    fn from(error: BlurError) -> Self {
        Self::Blur(error)
    }
}

impl fmt::Display for GpuBlurError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Context(error) => write!(formatter, "GPU context failed: {error}"),
            Self::ImageTooLarge => formatter.write_str("image dimensions exceed host limits"),
            Self::InputLength { expected, actual } => {
                write!(
                    formatter,
                    "expected {expected} input bytes, received {actual}"
                )
            }
            Self::Map(error) => write!(formatter, "GPU readback mapping failed: {error}"),
            Self::Poll(error) => write!(formatter, "GPU polling failed: {error}"),
            Self::Blur(error) => write!(formatter, "invalid blur configuration: {error}"),
        }
    }
}

impl Error for GpuBlurError {}

#[cfg(test)]
mod tests {
    use super::*;
    use motionforge_algorithms::blur_rgba8;

    #[test]
    fn gpu_blur_matches_reference_when_adapter_is_available() {
        let mut runner = match GaussianBlurRunner::new() {
            Ok(runner) => runner,
            Err(error) => {
                eprintln!("skipping GPU blur validation: {error}");
                return;
            }
        };
        let width = 17;
        let height = 13;
        let input = (0..width * height * 4)
            .map(|index| ((index * 37) % 256) as u8)
            .collect::<Vec<_>>();
        let config = GaussianBlur::new(2, 1.0).unwrap();
        let expected = blur_rgba8(&input, width, height, config).unwrap();
        let actual = runner.run_rgba8(&input, width, height, config).unwrap();

        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (*actual as i16 - *expected as i16).abs() <= 2,
                "pixel byte {index} differs: GPU={actual}, CPU={expected}"
            );
        }
    }
}
