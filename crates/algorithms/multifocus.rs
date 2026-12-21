use super::*;

/// Builds a Laplacian-pyramid focus stack from two or more pre-aligned RGBA8 images.
///
/// Pyramid construction, band selection, blending, and reconstruction are declared as graph
/// compute passes. Image registration is intentionally outside this algorithm's contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FocusStack {
    maximum_levels: u32,
}

impl FocusStack {
    /// Creates a focus-stack plan with at most `maximum_levels` pyramid levels.
    pub fn new(maximum_levels: u32) -> Result<Self, FocusStackError> {
        if maximum_levels == 0 {
            return Err(FocusStackError::ZeroLevels);
        }
        Ok(Self { maximum_levels })
    }

    /// Adds a complete Gaussian/Laplacian focus-fusion pipeline to the render graph.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        inputs: &[TextureId],
    ) -> Result<TextureId, FocusStackGraphError> {
        if inputs.len() < 2 {
            return Err(FocusStackGraphError::InputCount {
                minimum: 2,
                actual: inputs.len(),
            });
        }
        let first = graph
            .texture_desc(inputs[0])
            .ok_or(GraphError::UnknownTexture { texture: inputs[0] })?;
        if first.dimension != ResourceDimension::D2 || first.format != PixelFormat::Rgba8 {
            return Err(FocusStackGraphError::UnsupportedInput { index: 0 });
        }
        for (index, input) in inputs.iter().enumerate().skip(1) {
            let desc = graph
                .texture_desc(*input)
                .ok_or(GraphError::UnknownTexture { texture: *input })?;
            if desc.dimension != first.dimension
                || desc.format != first.format
                || desc.extent != first.extent
            {
                return Err(FocusStackGraphError::MismatchedInput { index });
            }
        }

        let width = first.extent.width;
        let height = first.extent.height;
        let mut extents = vec![(width, height)];
        while extents.len() < self.maximum_levels as usize {
            let (previous_width, previous_height) = *extents.last().expect("base extent exists");
            if previous_width == 1 && previous_height == 1 {
                break;
            }
            extents.push((previous_width.div_ceil(2), previous_height.div_ceil(2)));
        }

        let mut gaussian_pyramids = Vec::with_capacity(inputs.len());
        for (image_index, input) in inputs.iter().enumerate() {
            let linear = float_texture(graph, width, height)?;
            register_pass_shader(graph, "motionforge.focus.convert", CONVERT_WGSL)?;
            graph.add_compute_pass(ComputePass {
                label: format!("focus float conversion image {image_index}"),
                shader: ShaderId::new("motionforge.focus.convert"),
                reads: vec![*input],
                writes: vec![linear],
                workgroups: workgroups(width, height),
                parameters: dimensions(width, height, 0, 0),
            })?;
            let mut pyramid = vec![linear];
            for (level, (level_width, level_height)) in extents.iter().copied().enumerate().skip(1)
            {
                let output = float_texture(graph, level_width, level_height)?;
                let (source_width, source_height) = extents[level - 1];
                register_pass_shader(graph, "motionforge.focus.downsample", DOWNSAMPLE_WGSL)?;
                graph.add_compute_pass(ComputePass {
                    label: format!("focus Gaussian pyramid image {image_index} level {level}"),
                    shader: ShaderId::new("motionforge.focus.downsample"),
                    reads: vec![pyramid[level - 1]],
                    writes: vec![output],
                    workgroups: workgroups(level_width, level_height),
                    parameters: dimensions(source_width, source_height, level_width, level_height),
                })?;
                pyramid.push(output);
            }
            gaussian_pyramids.push(pyramid);
        }

        let coarsest = extents.len() - 1;
        let (coarse_width, coarse_height) = extents[coarsest];
        let mut fused = gaussian_pyramids[0][coarsest];
        for (image_index, pyramid) in gaussian_pyramids.iter().enumerate().skip(1) {
            let output = float_texture(graph, coarse_width, coarse_height)?;
            register_pass_shader(graph, "motionforge.focus.average", COARSE_AVERAGE_WGSL)?;
            graph.add_compute_pass(ComputePass {
                label: format!("focus coarse pyramid accumulation image {image_index}"),
                shader: ShaderId::new("motionforge.focus.average"),
                reads: vec![fused, pyramid[coarsest]],
                writes: vec![output],
                workgroups: workgroups(coarse_width, coarse_height),
                parameters: dimensions(coarse_width, coarse_height, image_index as u32, 0),
            })?;
            fused = output;
        }

        for level in (0..coarsest).rev() {
            let (level_width, level_height) = extents[level];
            let (coarse_width, coarse_height) = extents[level + 1];
            let mut fused_band = None;
            for (image_index, pyramid) in gaussian_pyramids.iter().enumerate() {
                let band = float_texture(graph, level_width, level_height)?;
                register_pass_shader(graph, "motionforge.focus.laplacian", LAPLACIAN_WGSL)?;
                graph.add_compute_pass(ComputePass {
                    label: format!("focus Laplacian image {image_index} level {level}"),
                    shader: ShaderId::new("motionforge.focus.laplacian"),
                    reads: vec![pyramid[level], pyramid[level + 1]],
                    writes: vec![band],
                    workgroups: workgroups(level_width, level_height),
                    parameters: dimensions(level_width, level_height, coarse_width, coarse_height),
                })?;
                let output = float_texture(graph, level_width, level_height)?;
                let (shader, reads, label) = if let Some(previous) = fused_band {
                    (
                        "motionforge.focus.accumulate",
                        vec![previous, band],
                        format!(
                            "focus weights and Laplacian blend image {image_index} level {level}"
                        ),
                    )
                } else {
                    (
                        "motionforge.focus.initialize",
                        vec![band],
                        format!("focus weights initialize level {level}"),
                    )
                };
                let source = if shader.ends_with("initialize") {
                    FOCUS_INITIALIZE_WGSL
                } else {
                    FOCUS_ACCUMULATE_WGSL
                };
                register_pass_shader(graph, shader, source)?;
                graph.add_compute_pass(ComputePass {
                    label,
                    shader: ShaderId::new(shader),
                    reads,
                    writes: vec![output],
                    workgroups: workgroups(level_width, level_height),
                    parameters: dimensions(level_width, level_height, 0, 0),
                })?;
                fused_band = Some(output);
            }
            let blended_band = fused_band.expect("at least two inputs were validated");

            let output = float_texture(graph, level_width, level_height)?;
            register_pass_shader(graph, "motionforge.focus.reconstruct", RECONSTRUCT_WGSL)?;
            graph.add_compute_pass(ComputePass {
                label: format!("focus pyramid reconstruct level {level}"),
                shader: ShaderId::new("motionforge.focus.reconstruct"),
                reads: vec![fused, blended_band, gaussian_pyramids[0][level]],
                writes: vec![output],
                workgroups: workgroups(level_width, level_height),
                parameters: dimensions(level_width, level_height, coarse_width, coarse_height),
            })?;
            fused = output;
        }

        let output = graph.create_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        register_pass_shader(graph, "motionforge.focus.output", OUTPUT_WGSL)?;
        graph.add_compute_pass(ComputePass {
            label: "focus stack RGBA8 output".into(),
            shader: ShaderId::new("motionforge.focus.output"),
            reads: vec![fused],
            writes: vec![output],
            workgroups: workgroups(width, height),
            parameters: dimensions(width, height, 0, 0),
        })?;
        Ok(output)
    }
}

/// Computes a deterministic CPU reference for a registered focus stack.
pub fn focus_stack_rgba8(
    inputs: &[Vec<u8>],
    width: u32,
    height: u32,
    maximum_levels: u32,
) -> Result<Vec<u8>, FocusStackError> {
    FocusStack::new(maximum_levels)?;
    if width == 0 || height == 0 {
        return Err(FocusStackError::InvalidExtent);
    }
    if inputs.len() < 2 {
        return Err(FocusStackError::InputCount {
            actual: inputs.len(),
        });
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(FocusStackError::ImageTooLarge)?;
    for (index, input) in inputs.iter().enumerate() {
        if input.len() != expected {
            return Err(FocusStackError::InputLength {
                index,
                expected,
                actual: input.len(),
            });
        }
    }

    let mut extents = vec![(width as usize, height as usize)];
    while extents.len() < maximum_levels as usize {
        let (w, h) = *extents.last().expect("base extent exists");
        if w == 1 && h == 1 {
            break;
        }
        extents.push((w.div_ceil(2), h.div_ceil(2)));
    }
    let mut pyramids: Vec<Vec<Vec<Vec<f32>>>> = inputs
        .iter()
        .map(|input| {
            vec![
                input
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|pixel| pixel.iter().map(|v| *v as f32 / 255.0).collect::<Vec<_>>())
                    .collect::<Vec<_>>(),
            ]
        })
        .collect::<Vec<_>>();
    for pyramid in &mut pyramids {
        for level in 1..extents.len() {
            let (sw, sh) = extents[level - 1];
            let (dw, dh) = extents[level];
            let mut next = vec![vec![0.0; 4]; dw * dh];
            for y in 0..dh {
                for x in 0..dw {
                    let taps = [
                        (x * 2, y * 2),
                        (x * 2 + 1, y * 2),
                        (x * 2, y * 2 + 1),
                        (x * 2 + 1, y * 2 + 1),
                    ];
                    for (tx, ty) in taps {
                        let source = &pyramid[level - 1][ty.min(sh - 1) * sw + tx.min(sw - 1)];
                        for c in 0..4 {
                            next[y * dw + x][c] += source[c] * 0.25;
                        }
                    }
                }
            }
            pyramid.push(next);
        }
    }
    let coarse = extents.len() - 1;
    let (cw, ch) = extents[coarse];
    let mut reconstructed = vec![vec![0.0; 4]; cw * ch];
    for pyramid in &pyramids {
        for (out, pixel) in reconstructed.iter_mut().zip(&pyramid[coarse]) {
            for c in 0..4 {
                out[c] += pixel[c] / inputs.len() as f32;
            }
        }
    }

    for level in (0..coarse).rev() {
        let (w, h) = extents[level];
        let (nw, nh) = extents[level + 1];
        let bands = pyramids
            .iter()
            .map(|pyramid| {
                (0..w * h)
                    .map(|index| {
                        let x = index % w;
                        let y = index / w;
                        let coarse_pixel =
                            bilinear(&pyramid[level + 1], nw, nh, x as f32 * 0.5, y as f32 * 0.5);
                        (0..4)
                            .map(|c| pyramid[level][index][c] - coarse_pixel[c])
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut next_reconstruction = vec![vec![0.0; 4]; w * h];
        for y in 0..h {
            for x in 0..w {
                let index = y * w + x;
                let scores = bands
                    .iter()
                    .map(|band| {
                        let mut score = 0.0;
                        for oy in -1..=1 {
                            for ox in -1..=1 {
                                let sx = (x as isize + ox).clamp(0, w as isize - 1) as usize;
                                let sy = (y as isize + oy).clamp(0, h as isize - 1) as usize;
                                let pixel = &band[sy * w + sx];
                                score +=
                                    (pixel[0] * 0.299 + pixel[1] * 0.587 + pixel[2] * 0.114).abs();
                            }
                        }
                        score
                    })
                    .collect::<Vec<_>>();
                let total = scores.iter().sum::<f32>();
                let mut detail = [0.0; 4];
                for (band, score) in bands.iter().zip(scores) {
                    let weight = if total > 1e-8 {
                        score / total
                    } else {
                        1.0 / inputs.len() as f32
                    };
                    for c in 0..3 {
                        detail[c] += band[index][c] * weight;
                    }
                }
                let coarse_pixel = bilinear(&reconstructed, nw, nh, x as f32 * 0.5, y as f32 * 0.5);
                for c in 0..3 {
                    next_reconstruction[index][c] = coarse_pixel[c] + detail[c];
                }
                next_reconstruction[index][3] = pyramids[0][level][index][3];
            }
        }
        reconstructed = next_reconstruction;
    }
    Ok(reconstructed
        .into_iter()
        .flat_map(|pixel| {
            pixel
                .into_iter()
                .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
        })
        .collect())
}

/// Errors for invalid focus-stack image or pyramid parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FocusStackError {
    /// The pyramid must contain at least one level.
    ZeroLevels,
    /// Focus stacking requires at least two inputs.
    InputCount {
        /// Number of inputs supplied.
        actual: usize,
    },
    /// Image dimensions must both be positive.
    InvalidExtent,
    /// The image allocation size overflowed.
    ImageTooLarge,
    /// An image byte length differs from the declared extent.
    InputLength {
        /// Zero-based index of the input with an invalid length.
        index: usize,
        /// Required input length in bytes.
        expected: usize,
        /// Actual input length in bytes.
        actual: usize,
    },
}

impl std::fmt::Display for FocusStackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for FocusStackError {}

/// Graph construction failures specific to focus-stack inputs.
#[derive(Debug)]
pub enum FocusStackGraphError {
    /// Graph resource validation failure.
    Graph(GraphError),
    /// Fewer than the required source images were supplied.
    InputCount {
        /// Minimum number of inputs required.
        minimum: usize,
        /// Number of inputs supplied.
        actual: usize,
    },
    /// An input is not a two-dimensional RGBA8 texture.
    UnsupportedInput {
        /// Zero-based index of the affected input or sample.
        index: usize,
    },
    /// Input descriptors do not have matching extents and formats.
    MismatchedInput {
        /// Zero-based index of the affected input or sample.
        index: usize,
    },
}

impl From<GraphError> for FocusStackGraphError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
}
impl std::fmt::Display for FocusStackGraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for FocusStackGraphError {}

fn float_texture(
    graph: &mut RenderGraph,
    width: u32,
    height: u32,
) -> Result<TextureId, GraphError> {
    graph.create_texture(TextureDesc::rgba32_float_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::STORAGE,
    ))
}
fn dimensions(width: u32, height: u32, other_width: u32, other_height: u32) -> Vec<u8> {
    [width, height, other_width, other_height]
        .into_iter()
        .flat_map(u32::to_ne_bytes)
        .collect()
}
fn workgroups(width: u32, height: u32) -> [u32; 3] {
    [width.div_ceil(16), height.div_ceil(16), 1]
}
fn register_pass_shader(graph: &mut RenderGraph, id: &str, source: &str) -> Result<(), GraphError> {
    graph.register_wgsl(ShaderId::new(id), source)?;
    Ok(())
}
fn bilinear(image: &[Vec<f32>], width: usize, height: usize, x: f32, y: f32) -> Vec<f32> {
    let x0 = x.floor().clamp(0.0, (width - 1) as f32) as usize;
    let y0 = y.floor().clamp(0.0, (height - 1) as f32) as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let tx = (x - x.floor()).clamp(0.0, 1.0);
    let ty = (y - y.floor()).clamp(0.0, 1.0);
    (0..4)
        .map(|c| {
            image[y0 * width + x0][c] * (1.0 - tx) * (1.0 - ty)
                + image[y0 * width + x1][c] * tx * (1.0 - ty)
                + image[y1 * width + x0][c] * (1.0 - tx) * ty
                + image[y1 * width + x1][c] * tx * ty
        })
        .collect()
}

const DOWNSAMPLE_WGSL: &str = include_str!("shaders/focus_downsample_wgsl.wgsl");
const CONVERT_WGSL: &str = include_str!("shaders/focus_convert_wgsl.wgsl");
const LAPLACIAN_WGSL: &str = include_str!("shaders/focus_laplacian_wgsl.wgsl");
const RECONSTRUCT_WGSL: &str = include_str!("shaders/focus_reconstruct_wgsl.wgsl");
const OUTPUT_WGSL: &str = include_str!("shaders/focus_output_wgsl.wgsl");

const COARSE_AVERAGE_WGSL: &str = include_str!("shaders/focus_average_wgsl.wgsl");
const FOCUS_INITIALIZE_WGSL: &str = include_str!("shaders/focus_initialize_wgsl.wgsl");
const FOCUS_ACCUMULATE_WGSL: &str = include_str!("shaders/focus_accumulate_wgsl.wgsl");
