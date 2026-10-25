//! Reusable image algorithms and shader assets for MotionForge.
//!
//! Algorithms in this crate describe work in terms of neutral MotionForge resources. They do
//! not own a wgpu device and can provide a deterministic host reference for validation.

use motionforge_core::{Extent, PixelFormat, ResourceDimension, TextureUsage};
use motionforge_gpu::{ComputePass, GraphError, RenderGraph, ShaderId, TextureId};

/// Configuration for a separable Gaussian blur.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianBlur {
    /// Radius of the kernel in pixels on either side of the center.
    pub radius: u32,
    /// Standard deviation of the Gaussian kernel.
    pub sigma: f32,
}

impl GaussianBlur {
    /// Creates a blur configuration after validating its numerical parameters.
    pub fn new(radius: u32, sigma: f32) -> Result<Self, BlurError> {
        if radius == 0 {
            return Err(BlurError::ZeroRadius);
        }
        if radius > 31 {
            return Err(BlurError::RadiusTooLarge {
                maximum: 31,
                actual: radius,
            });
        }
        if !sigma.is_finite() || sigma <= 0.0 {
            return Err(BlurError::InvalidSigma);
        }
        Ok(Self { radius, sigma })
    }

    /// Returns normalized kernel weights from left to right.
    pub fn weights(self) -> Vec<f32> {
        let radius = self.radius as i32;
        let scale = 1.0 / (2.0 * self.sigma * self.sigma);
        let mut weights = (-radius..=radius)
            .map(|offset| (-(offset * offset) as f32 * scale).exp())
            .collect::<Vec<_>>();
        let sum = weights.iter().sum::<f32>();
        for weight in &mut weights {
            *weight /= sum;
        }
        weights
    }

    /// Returns the number of workgroups needed for a 2D image.
    pub fn workgroups(self, extent: Extent, workgroup_size: [u32; 2]) -> [u32; 3] {
        [
            extent.width.div_ceil(workgroup_size[0]),
            extent.height.div_ceil(workgroup_size[1]),
            1,
        ]
    }

    /// Encodes the two-pass blur into a neutral render graph.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, GraphError> {
        let input_desc = graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        if input_desc.dimension != ResourceDimension::D2 || input_desc.format != PixelFormat::Rgba8
        {
            return Err(GraphError::UnsupportedTextureFormat { texture: input });
        }

        let intermediate = graph.create_texture(motionforge_core::TextureDesc::rgba8_2d(
            input_desc.extent.width,
            input_desc.extent.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        let output = graph.create_texture(motionforge_core::TextureDesc::rgba8_2d(
            input_desc.extent.width,
            input_desc.extent.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        let parameters = self.parameters(input_desc.extent);
        let workgroups = self.workgroups(input_desc.extent, [16, 16]);

        graph.add_compute_pass(ComputePass {
            label: "gaussian blur horizontal".into(),
            shader: ShaderId::new("motionforge.gaussian.horizontal"),
            reads: vec![input],
            writes: vec![intermediate],
            workgroups,
            parameters: parameters.clone(),
        })?;
        graph.add_compute_pass(ComputePass {
            label: "gaussian blur vertical".into(),
            shader: ShaderId::new("motionforge.gaussian.vertical"),
            reads: vec![intermediate],
            writes: vec![output],
            workgroups,
            parameters,
        })?;

        Ok(output)
    }

    /// Serializes the stable uniform payload expected by the blur shaders.
    pub fn parameters(self, extent: Extent) -> Vec<u8> {
        let mut bytes = vec![0_u8; 4 * 4 + 64 * 4];
        bytes[0..4].copy_from_slice(&extent.width.to_ne_bytes());
        bytes[4..8].copy_from_slice(&extent.height.to_ne_bytes());
        bytes[8..12].copy_from_slice(&self.radius.to_ne_bytes());
        for (index, weight) in self.weights().into_iter().enumerate() {
            let start = 16 + index * 4;
            bytes[start..start + 4].copy_from_slice(&weight.to_ne_bytes());
        }
        bytes
    }
}

/// Applies a separable Gaussian blur to a packed RGBA8 image on the host.
pub fn blur_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: GaussianBlur,
) -> Result<Vec<u8>, BlurError> {
    let extent = Extent::new_2d(width, height);
    let expected = extent
        .element_count()
        .and_then(|pixels| pixels.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
        .ok_or(BlurError::ImageTooLarge)?;
    if input.len() != expected {
        return Err(BlurError::InputLength {
            expected,
            actual: input.len(),
        });
    }

    let weights = config.weights();
    let radius = config.radius as i32;
    let mut horizontal = vec![0_u8; input.len()];
    let mut output = vec![0_u8; input.len()];

    for y in 0..height as i32 {
        for x in 0..width as i32 {
            let pixel = (y * width as i32 + x) as usize * 4;
            for channel in 0..4 {
                let mut value = 0.0;
                for (index, offset) in (-radius..=radius).enumerate() {
                    let sample_x = (x + offset).clamp(0, width as i32 - 1);
                    let sample = (y * width as i32 + sample_x) as usize * 4 + channel;
                    value += input[sample] as f32 * weights[index];
                }
                horizontal[pixel + channel] = value.round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    for y in 0..height as i32 {
        for x in 0..width as i32 {
            let pixel = (y * width as i32 + x) as usize * 4;
            for channel in 0..4 {
                let mut value = 0.0;
                for (index, offset) in (-radius..=radius).enumerate() {
                    let sample_y = (y + offset).clamp(0, height as i32 - 1);
                    let sample = (sample_y * width as i32 + x) as usize * 4 + channel;
                    value += horizontal[sample] as f32 * weights[index];
                }
                output[pixel + channel] = value.round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    Ok(output)
}

/// Encodes a Sobel gradient magnitude pass for an RGBA8 image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sobel;

impl Sobel {
    /// Encodes the Sobel pass and returns an RGBA8 output texture.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, GraphError> {
        let input_desc = graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        if input_desc.dimension != ResourceDimension::D2 || input_desc.format != PixelFormat::Rgba8
        {
            return Err(GraphError::UnsupportedTextureFormat { texture: input });
        }
        let output = graph.create_texture(motionforge_core::TextureDesc::rgba8_2d(
            input_desc.extent.width,
            input_desc.extent.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        graph.add_compute_pass(ComputePass {
            label: "sobel gradient".into(),
            shader: ShaderId::new("motionforge.sobel.gradient"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [
                input_desc.extent.width.div_ceil(16),
                input_desc.extent.height.div_ceil(16),
                1,
            ],
            parameters: self.parameters(input_desc.extent),
        })?;
        Ok(output)
    }

    /// Serializes the dimensions consumed by the Sobel shader.
    pub fn parameters(self, extent: Extent) -> Vec<u8> {
        let mut bytes = vec![0_u8; 16];
        bytes[0..4].copy_from_slice(&extent.width.to_ne_bytes());
        bytes[4..8].copy_from_slice(&extent.height.to_ne_bytes());
        bytes
    }
}

/// Applies a Sobel gradient magnitude to a packed RGBA8 image on the host.
pub fn sobel_rgba8(input: &[u8], width: u32, height: u32) -> Result<Vec<u8>, SobelError> {
    let extent = Extent::new_2d(width, height);
    let expected = extent
        .element_count()
        .and_then(|pixels| pixels.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
        .ok_or(SobelError::ImageTooLarge)?;
    if input.len() != expected {
        return Err(SobelError::InputLength {
            expected,
            actual: input.len(),
        });
    }
    if width == 0 || height == 0 {
        return Ok(Vec::new());
    }

    let luma = |x: i32, y: i32| {
        let x = x.clamp(0, width as i32 - 1) as usize;
        let y = y.clamp(0, height as i32 - 1) as usize;
        let index = (y * width as usize + x) * 4;
        0.299 * input[index] as f32
            + 0.587 * input[index + 1] as f32
            + 0.114 * input[index + 2] as f32
    };
    let mut output = vec![0_u8; input.len()];
    for y in 0..height as i32 {
        for x in 0..width as i32 {
            let gx = luma(x + 1, y - 1) + 2.0 * luma(x + 1, y) + luma(x + 1, y + 1)
                - luma(x - 1, y - 1)
                - 2.0 * luma(x - 1, y)
                - luma(x - 1, y + 1);
            let gy = luma(x - 1, y + 1) + 2.0 * luma(x, y + 1) + luma(x + 1, y + 1)
                - luma(x - 1, y - 1)
                - 2.0 * luma(x, y - 1)
                - luma(x + 1, y - 1);
            let magnitude = (gx.mul_add(gx, gy * gy)).sqrt().clamp(0.0, 255.0) as u8;
            let index = (y as usize * width as usize + x as usize) * 4;
            output[index..index + 3].fill(magnitude);
            output[index + 3] = input[index + 3];
        }
    }
    Ok(output)
}

/// Shader source for the Sobel gradient pass.
pub const SOBEL_WGSL: &str = r#"
struct SobelParams {
    width: u32,
    height: u32,
    _padding: vec2<u32>,
};

@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: SobelParams;

fn luma(pixel: vec4<f32>) -> f32 {
    return dot(pixel.rgb, vec3<f32>(0.299, 0.587, 0.114));
}

fn sample_luma(center: vec2<i32>) -> f32 {
    let clamped = clamp(center, vec2<i32>(0), vec2<i32>(i32(params.width) - 1, i32(params.height) - 1));
    return luma(textureLoad(input_texture, clamped, 0));
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.height) { return; }
    let center = vec2<i32>(id.xy);
    let gx = sample_luma(center + vec2<i32>(1, -1))
        + 2.0 * sample_luma(center + vec2<i32>(1, 0))
        + sample_luma(center + vec2<i32>(1, 1))
        - sample_luma(center + vec2<i32>(-1, -1))
        - 2.0 * sample_luma(center + vec2<i32>(-1, 0))
        - sample_luma(center + vec2<i32>(-1, 1));
    let gy = sample_luma(center + vec2<i32>(-1, 1))
        + 2.0 * sample_luma(center + vec2<i32>(0, 1))
        + sample_luma(center + vec2<i32>(1, 1))
        - sample_luma(center + vec2<i32>(-1, -1))
        - 2.0 * sample_luma(center + vec2<i32>(0, -1))
        - sample_luma(center + vec2<i32>(1, -1));
    let magnitude = clamp(sqrt(gx * gx + gy * gy), 0.0, 1.0);
    let alpha = textureLoad(input_texture, center, 0).a;
    textureStore(output_texture, center, vec4<f32>(magnitude, magnitude, magnitude, alpha));
}
"#;

/// Errors returned by the reference Sobel implementation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SobelError {
    /// The image dimensions exceed host allocation limits.
    ImageTooLarge,
    /// The input slice does not match the declared RGBA8 image dimensions.
    InputLength { expected: usize, actual: usize },
}

impl std::fmt::Display for SobelError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ImageTooLarge => {
                formatter.write_str("image dimensions exceed host allocation limits")
            }
            Self::InputLength { expected, actual } => {
                write!(
                    formatter,
                    "expected {expected} RGBA8 bytes, received {actual}"
                )
            }
        }
    }
}

impl std::error::Error for SobelError {}

/// Shader source for the horizontal Gaussian pass.
pub const GAUSSIAN_HORIZONTAL_WGSL: &str = r#"
struct BlurParams {
    width: u32,
    height: u32,
    radius: u32,
    _padding: u32,
    weights: array<vec4<f32>, 16>,
};

@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: BlurParams;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.height) { return; }
    let center = vec2<i32>(id.xy);
    var value = vec4<f32>(0.0);
    for (var i: i32 = -i32(params.radius); i <= i32(params.radius); i++) {
        let sample = clamp(center + vec2<i32>(i, 0), vec2<i32>(0), vec2<i32>(i32(params.width) - 1, i32(params.height) - 1));
        let weight_index = u32(i + i32(params.radius));
        value += textureLoad(input_texture, sample, 0)
            * params.weights[weight_index / 4u][weight_index % 4u];
    }
    textureStore(output_texture, center, value);
}
"#;

/// Shader source for the vertical Gaussian pass.
pub const GAUSSIAN_VERTICAL_WGSL: &str = r#"
struct BlurParams {
    width: u32,
    height: u32,
    radius: u32,
    _padding: u32,
    weights: array<vec4<f32>, 16>,
};

@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: BlurParams;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.height) { return; }
    let center = vec2<i32>(id.xy);
    var value = vec4<f32>(0.0);
    for (var i: i32 = -i32(params.radius); i <= i32(params.radius); i++) {
        let sample = clamp(center + vec2<i32>(0, i), vec2<i32>(0), vec2<i32>(i32(params.width) - 1, i32(params.height) - 1));
        let weight_index = u32(i + i32(params.radius));
        value += textureLoad(input_texture, sample, 0)
            * params.weights[weight_index / 4u][weight_index % 4u];
    }
    textureStore(output_texture, center, value);
}
"#;

/// Errors returned by the reference blur implementation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BlurError {
    /// A zero-radius kernel is not useful as a blur.
    ZeroRadius,
    /// The initial fixed-size shader parameter array supports radii up to 31.
    RadiusTooLarge { maximum: u32, actual: u32 },
    /// Sigma must be finite and positive.
    InvalidSigma,
    /// The image dimensions overflowed a host allocation size.
    ImageTooLarge,
    /// The input slice does not match the declared RGBA8 image dimensions.
    InputLength { expected: usize, actual: usize },
}

impl std::fmt::Display for BlurError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ZeroRadius => formatter.write_str("blur radius must be positive"),
            Self::RadiusTooLarge { maximum, actual } => {
                write!(
                    formatter,
                    "blur radius {actual} exceeds the maximum supported radius {maximum}"
                )
            }
            Self::InvalidSigma => formatter.write_str("blur sigma must be finite and positive"),
            Self::ImageTooLarge => {
                formatter.write_str("image dimensions exceed host allocation limits")
            }
            Self::InputLength { expected, actual } => {
                write!(
                    formatter,
                    "expected {expected} RGBA8 bytes, received {actual}"
                )
            }
        }
    }
}

impl std::error::Error for BlurError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blur_preserves_constant_image() {
        let input = vec![128_u8; 4 * 4 * 4];
        let config = GaussianBlur::new(2, 1.0).unwrap();
        let output = blur_rgba8(&input, 4, 4, config).unwrap();
        assert_eq!(output, input);
    }

    #[test]
    fn workgroups_cover_partial_tiles() {
        let config = GaussianBlur::new(1, 1.0).unwrap();
        assert_eq!(
            config.workgroups(Extent::new_2d(17, 33), [16, 16]),
            [2, 3, 1]
        );
    }

    #[test]
    fn blur_builds_two_pass_graph() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(motionforge_core::TextureDesc::rgba8_2d(
                32,
                24,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let output = GaussianBlur::new(2, 1.0)
            .unwrap()
            .add_to_graph(&mut graph, input)
            .unwrap();
        let plan = graph.finish().unwrap();

        assert_eq!(plan.passes().len(), 2);
        assert_eq!(plan.textures().last().unwrap().id, output);
    }

    #[test]
    fn sobel_detects_a_vertical_edge() {
        let mut input = vec![0_u8; 5 * 5 * 4];
        for y in 0..5 {
            for x in 3..5 {
                input[(y * 5 + x) * 4..(y * 5 + x) * 4 + 3].fill(255);
                input[(y * 5 + x) * 4 + 3] = 255;
            }
        }
        let output = sobel_rgba8(&input, 5, 5).unwrap();
        assert!(output[(2 * 5 + 2) * 4] > 200);
        assert_eq!(output[(2 * 5 + 2) * 4 + 3], input[(2 * 5 + 2) * 4 + 3]);
    }

    #[test]
    fn sobel_builds_one_pass_graph() {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(motionforge_core::TextureDesc::rgba8_2d(
                32,
                24,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let output = Sobel.add_to_graph(&mut graph, input).unwrap();
        let plan = graph.finish().unwrap();
        assert_eq!(plan.passes().len(), 1);
        assert_eq!(plan.textures().last().unwrap().id, output);
    }
}
