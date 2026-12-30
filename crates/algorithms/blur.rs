use super::*;

/// Configuration for a separable Gaussian blur.
///
/// Use [`GaussianBlur::new`] to validate a radius in `1..=31` and a finite, positive sigma.
/// The fields are public, so struct literals must satisfy the same requirements.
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
            .map(|offset| {
                // The center is exact even when a tiny sigma makes the reciprocal infinite.
                if offset == 0 {
                    1.0
                } else {
                    (-(offset * offset) as f32 * scale).exp()
                }
            })
            .collect::<Vec<_>>();
        let sum = weights.iter().sum::<f32>();
        for weight in &mut weights {
            *weight /= sum;
        }
        weights
    }

    /// Returns the number of workgroups needed to cover a 2D image.
    ///
    /// Both `workgroup_size` dimensions must be nonzero. The rounded-up dispatch may include
    /// invocations outside the image extent, so the shader must guard those invocations.
    pub fn workgroups(self, extent: Extent, workgroup_size: [u32; 2]) -> [u32; 3] {
        [
            extent.width.div_ceil(workgroup_size[0]),
            extent.height.div_ceil(workgroup_size[1]),
            1,
        ]
    }

    /// Declares horizontal and vertical blur passes in a neutral render graph.
    ///
    /// The input must be a 2D RGBA8, RGBA16Float, or RGBA32Float texture in `graph`.
    /// Returns the graph-local output texture; execution and readback remain the caller's job.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, GraphError> {
        let input_desc = graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        if input_desc.dimension != ResourceDimension::D2
            || !matches!(
                input_desc.format,
                PixelFormat::Rgba8 | PixelFormat::Rgba16Float | PixelFormat::Rgba32Float
            )
        {
            return Err(GraphError::UnsupportedTextureFormat { texture: input });
        }

        let intermediate = graph.create_texture(fluxen_core::TextureDesc {
            format: input_desc.format,
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ..input_desc
        })?;
        let output = graph.create_texture(fluxen_core::TextureDesc {
            format: input_desc.format,
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ..input_desc
        })?;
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

/// Applies a separable Gaussian blur to a tightly packed RGBA8 image on the host.
///
/// The input length must equal `width * height * 4`. Edges clamp to the nearest pixel, and
/// each channel, including alpha, is rounded and clamped to a byte after each separable pass.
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

/// Applies the host blur reference through a deterministic tiled schedule.
pub fn blur_rgba8_tiled(
    input: &[u8],
    width: u32,
    height: u32,
    config: GaussianBlur,
    tile_shape: TileShape,
    border: BorderPolicy,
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
    if tile_shape.halo < config.radius {
        return Err(BlurError::InsufficientHalo {
            required: config.radius,
            actual: tile_shape.halo,
        });
    }
    let grid = TileGrid::new(extent, tile_shape).map_err(BlurError::InvalidTileGrid)?;
    let weights = config.weights();
    let radius = config.radius as i32;
    let mut output = vec![0_u8; input.len()];

    for coord in grid.tiles() {
        let window = grid.window(coord).map_err(BlurError::InvalidTileGrid)?;
        for y in window.core.y..window.core.y + window.core.height {
            for x in window.core.x..window.core.x + window.core.width {
                let destination = (y * width + x) as usize * 4;
                for channel in 0..4 {
                    let mut vertical = 0.0;
                    for (index, y_offset) in (-radius..=radius).enumerate() {
                        let sample_y = y as i32 + y_offset;
                        let mut horizontal = 0.0;
                        for (x_index, x_offset) in (-radius..=radius).enumerate() {
                            horizontal += sample_channel(
                                input,
                                width,
                                height,
                                x as i32 + x_offset,
                                sample_y,
                                channel,
                                border,
                            ) * weights[x_index];
                        }
                        vertical += horizontal.round() * weights[index];
                    }
                    output[destination + channel] = vertical.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    Ok(output)
}

fn sample_channel(
    input: &[u8],
    width: u32,
    height: u32,
    x: i32,
    y: i32,
    channel: usize,
    border: BorderPolicy,
) -> f32 {
    let x = map_border_coordinate(x, width as i32, border);
    let y = map_border_coordinate(y, height as i32, border);
    match (x, y) {
        (Some(x), Some(y)) => input[(y as u32 * width + x as u32) as usize * 4 + channel] as f32,
        _ => match border {
            BorderPolicy::Constant(value) => value[channel].clamp(0.0, 1.0) * 255.0,
            _ => 0.0,
        },
    }
}

fn map_border_coordinate(coordinate: i32, size: i32, border: BorderPolicy) -> Option<i32> {
    if coordinate >= 0 && coordinate < size {
        return Some(coordinate);
    }
    match border {
        BorderPolicy::Clamp => Some(coordinate.clamp(0, size - 1)),
        BorderPolicy::Wrap => Some(coordinate.rem_euclid(size)),
        BorderPolicy::Mirror => {
            if size == 1 {
                Some(0)
            } else {
                let period = size * 2 - 2;
                let reflected = coordinate.rem_euclid(period);
                Some(if reflected < size {
                    reflected
                } else {
                    period - reflected
                })
            }
        }
        BorderPolicy::Constant(_) | BorderPolicy::Transparent => None,
    }
}

/// Computes a two-dimensional radix-2 FFT over a row-major complex image.
pub fn fft_2d(input: &[Complex32], width: u32, height: u32) -> Result<Vec<Complex32>, FftError> {
    fft_2d_with_direction(input, width, height, false)
}

/// Computes the normalized inverse two-dimensional radix-2 FFT.
pub fn ifft_2d(input: &[Complex32], width: u32, height: u32) -> Result<Vec<Complex32>, FftError> {
    fft_2d_with_direction(input, width, height, true)
}

fn fft_2d_with_direction(
    input: &[Complex32],
    width: u32,
    height: u32,
    inverse: bool,
) -> Result<Vec<Complex32>, FftError> {
    if width == 0 || height == 0 {
        return Err(FftError::ZeroExtent);
    }
    if !width.is_power_of_two() || !height.is_power_of_two() {
        return Err(FftError::NonPowerOfTwo);
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .ok_or(FftError::InputLength {
            expected: usize::MAX,
            actual: input.len(),
        })?;
    if input.len() != expected {
        return Err(FftError::InputLength {
            expected,
            actual: input.len(),
        });
    }

    let mut output = input.to_vec();
    let width = width as usize;
    let height = height as usize;
    for row in output.chunks_exact_mut(width) {
        fft_1d(row, inverse);
    }

    let mut column = vec![Complex32::default(); height];
    for x in 0..width {
        for y in 0..height {
            column[y] = output[y * width + x];
        }
        fft_1d(&mut column, inverse);
        for y in 0..height {
            output[y * width + x] = column[y];
        }
    }
    Ok(output)
}

fn fft_1d(values: &mut [Complex32], inverse: bool) {
    let length = values.len();
    let mut j = 0;
    for i in 1..length {
        let mut bit = length >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            values.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut block = 2;
    while block <= length {
        let angle = sign * 2.0 * std::f32::consts::PI / block as f32;
        let step = Complex32::new(angle.cos(), angle.sin());
        for start in (0..length).step_by(block) {
            let mut twiddle = Complex32::new(1.0, 0.0);
            for offset in 0..block / 2 {
                let even = values[start + offset];
                let odd = values[start + offset + block / 2];
                let product = Complex32::new(
                    odd.re * twiddle.re - odd.im * twiddle.im,
                    odd.re * twiddle.im + odd.im * twiddle.re,
                );
                values[start + offset] = Complex32::new(even.re + product.re, even.im + product.im);
                values[start + offset + block / 2] =
                    Complex32::new(even.re - product.re, even.im - product.im);
                twiddle = Complex32::new(
                    twiddle.re * step.re - twiddle.im * step.im,
                    twiddle.re * step.im + twiddle.im * step.re,
                );
            }
        }
        block <<= 1;
    }

    if inverse {
        let scale = 1.0 / length as f32;
        for value in values {
            value.re *= scale;
            value.im *= scale;
        }
    }
}

/// Estimates a translation with phase correlation over luminance spectra.
///
/// The dimensions must be powers of two. The returned displacement follows the same convention
/// as [`cross_correlate_rgba8`]: a current frame shifted right by one pixel produces `dx = 1`.
pub fn phase_correlate_rgba8(
    reference: &[u8],
    current: &[u8],
    width: u32,
    height: u32,
) -> Result<TranslationEstimate, MotionError> {
    if width == 0 || height == 0 || !width.is_power_of_two() || !height.is_power_of_two() {
        return Err(MotionError::InvalidFftExtent);
    }
    let extent = Extent::new_2d(width, height);
    let expected = extent
        .element_count()
        .and_then(|pixels| pixels.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
        .ok_or(MotionError::ImageTooLarge)?;
    if reference.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: reference.len(),
        });
    }
    if current.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: current.len(),
        });
    }

    let to_luminance = |pixels: &[u8]| {
        pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| {
                Complex32::new(
                    0.299 * pixel[0] as f32 + 0.587 * pixel[1] as f32 + 0.114 * pixel[2] as f32,
                    0.0,
                )
            })
            .collect::<Vec<_>>()
    };
    let reference_spectrum = fft_2d(&to_luminance(reference), width, height)
        .map_err(|_| MotionError::InvalidFftExtent)?;
    let current_spectrum =
        fft_2d(&to_luminance(current), width, height).map_err(|_| MotionError::InvalidFftExtent)?;
    let cross_power = reference_spectrum
        .iter()
        .zip(current_spectrum.iter())
        .map(|(reference, current)| {
            let product = Complex32::new(
                current.re * reference.re + current.im * reference.im,
                current.im * reference.re - current.re * reference.im,
            );
            let magnitude = (product.re * product.re + product.im * product.im).sqrt();
            if magnitude > f32::EPSILON {
                Complex32::new(product.re / magnitude, product.im / magnitude)
            } else {
                Complex32::default()
            }
        })
        .collect::<Vec<_>>();
    let correlation =
        ifft_2d(&cross_power, width, height).map_err(|_| MotionError::InvalidFftExtent)?;
    let (peak, value) = correlation
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.re.total_cmp(&right.re))
        .map(|(index, value)| (index, value.re))
        .ok_or(MotionError::InvalidFftExtent)?;
    let x = peak % width as usize;
    let y = peak / width as usize;
    let dx = if x <= width as usize / 2 {
        x as i32
    } else {
        x as i32 - width as i32
    };
    let dy = if y <= height as usize / 2 {
        y as i32
    } else {
        y as i32 - height as i32
    };
    Ok(TranslationEstimate {
        dx,
        dy,
        score: value.clamp(0.0, 1.0),
    })
}

/// Extracts a translation estimate from an RGBA32Float correlation-surface readback.
///
/// The real channel is treated as the correlation score. The displacement convention matches
/// [`phase_correlate_rgba8`]: a current frame shifted right by one pixel produces `dx = 1`.
pub fn translation_from_correlation_surface(
    surface: &[u8],
    width: u32,
    height: u32,
) -> Result<TranslationEstimate, MotionError> {
    if width == 0 || height == 0 || !width.is_power_of_two() || !height.is_power_of_two() {
        return Err(MotionError::InvalidFftExtent);
    }
    let pixels = Extent::new_2d(width, height)
        .element_count()
        .ok_or(MotionError::ImageTooLarge)?;
    let expected = pixels
        .checked_mul(PixelFormat::Rgba32Float.bytes_per_texel())
        .ok_or(MotionError::ImageTooLarge)?;
    if surface.len() != expected {
        return Err(MotionError::CorrelationSurfaceLength {
            expected,
            actual: surface.len(),
        });
    }

    let (peak, score) = surface
        .as_chunks::<16>()
        .0
        .iter()
        .enumerate()
        .map(|(index, texel)| {
            (
                index,
                f32::from_ne_bytes(texel[0..4].try_into().expect("RGBA32Float red channel")),
            )
        })
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .ok_or(MotionError::InvalidFftExtent)?;
    let x = peak % width as usize;
    let y = peak / width as usize;
    Ok(TranslationEstimate {
        dx: if x <= width as usize / 2 {
            x as i32
        } else {
            x as i32 - width as i32
        },
        dy: if y <= height as usize / 2 {
            y as i32
        } else {
            y as i32 - height as i32
        },
        score: score.clamp(0.0, 1.0),
    })
}

/// Estimates an integer translation using normalized luminance cross-correlation.
///
/// `dx` and `dy` describe where a reference pixel is found in `current`: a frame shifted one
/// pixel right therefore produces `dx = 1`. This deterministic host implementation is a
/// correctness reference for a future GPU FFT/phase-correlation path.
pub fn cross_correlate_rgba8(
    reference: &[u8],
    current: &[u8],
    width: u32,
    height: u32,
    max_shift: u32,
) -> Result<TranslationEstimate, MotionError> {
    let extent = Extent::new_2d(width, height);
    let expected = extent
        .element_count()
        .and_then(|pixels| pixels.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
        .ok_or(MotionError::ImageTooLarge)?;
    if reference.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: reference.len(),
        });
    }
    if current.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: current.len(),
        });
    }
    if width == 0 || height == 0 || max_shift >= width || max_shift >= height {
        return Err(MotionError::InvalidSearchWindow);
    }

    let luminance = |pixels: &[u8], x: u32, y: u32| {
        let index = ((y * width + x) * 4) as usize;
        0.299 * pixels[index] as f32
            + 0.587 * pixels[index + 1] as f32
            + 0.114 * pixels[index + 2] as f32
    };
    let limit = max_shift as i32;
    let mut best = TranslationEstimate {
        dx: 0,
        dy: 0,
        score: f32::NEG_INFINITY,
    };

    for dy in -limit..=limit {
        for dx in -limit..=limit {
            let x_start = (-dx).max(0) as u32;
            let y_start = (-dy).max(0) as u32;
            let x_end = (width as i32 - dx).min(width as i32) as u32;
            let y_end = (height as i32 - dy).min(height as i32) as u32;
            let sample_count = (x_end - x_start) * (y_end - y_start);
            if sample_count == 0 {
                continue;
            }

            let mut reference_sum = 0.0;
            let mut current_sum = 0.0;
            for y in y_start..y_end {
                for x in x_start..x_end {
                    reference_sum += luminance(reference, x, y);
                    current_sum +=
                        luminance(current, (x as i32 + dx) as u32, (y as i32 + dy) as u32);
                }
            }
            let count = sample_count as f32;
            let reference_mean = reference_sum / count;
            let current_mean = current_sum / count;
            let mut covariance = 0.0;
            let mut reference_variance = 0.0;
            let mut current_variance = 0.0;
            for y in y_start..y_end {
                for x in x_start..x_end {
                    let reference_value = luminance(reference, x, y) - reference_mean;
                    let current_value =
                        luminance(current, (x as i32 + dx) as u32, (y as i32 + dy) as u32)
                            - current_mean;
                    covariance += reference_value * current_value;
                    reference_variance += reference_value * reference_value;
                    current_variance += current_value * current_value;
                }
            }
            let denominator = (reference_variance * current_variance).sqrt();
            let score = if denominator > f32::EPSILON {
                covariance / denominator
            } else if (reference_mean - current_mean).abs() <= f32::EPSILON {
                1.0
            } else {
                0.0
            };
            if score > best.score {
                best = TranslationEstimate { dx, dy, score };
            }
        }
    }

    Ok(best)
}

/// Estimates a dense subpixel motion field with a deterministic Lucas–Kanade reference.
///
/// Border samples and locally singular neighborhoods return zero confidence. Positive `dx`
/// means that the current frame moved right relative to the reference frame.
pub fn dense_optical_flow_rgba8(
    reference: &[u8],
    current: &[u8],
    width: u32,
    height: u32,
    window_radius: u32,
) -> Result<DenseMotionField, MotionError> {
    let extent = Extent::new_2d(width, height);
    let expected = extent
        .element_count()
        .and_then(|pixels| pixels.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
        .ok_or(MotionError::ImageTooLarge)?;
    if reference.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: reference.len(),
        });
    }
    if current.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: current.len(),
        });
    }
    if window_radius == 0
        || width <= window_radius.saturating_mul(2).saturating_add(2)
        || height <= window_radius.saturating_mul(2).saturating_add(2)
    {
        return Err(MotionError::InvalidFlowWindow);
    }

    let luminance = |pixels: &[u8]| {
        pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| {
                0.299 * pixel[0] as f32 + 0.587 * pixel[1] as f32 + 0.114 * pixel[2] as f32
            })
            .collect::<Vec<_>>()
    };
    let reference = luminance(reference);
    let current = luminance(current);
    let mut values = vec![DenseMotionVector::default(); (width * height) as usize];
    if window_radius >= 5 {
        dense_optical_flow_separable(
            &reference,
            &current,
            width,
            height,
            window_radius,
            &mut values,
        );
    } else {
        dense_optical_flow_region(
            &reference,
            &current,
            width,
            height,
            window_radius,
            FlowRegion {
                x_start: 0,
                x_end: width,
                y_start: 0,
                y_end: height,
            },
            &mut values,
        );
    }
    Ok(DenseMotionField::new(width, height, values))
}

type FlowStructure = [f32; 6];

fn dense_optical_flow_separable(
    reference: &[f32],
    current: &[f32],
    width: u32,
    height: u32,
    window_radius: u32,
    values: &mut [DenseMotionVector],
) {
    let radius = window_radius as usize;
    let window_length = radius * 2 + 1;
    let width = width as usize;
    let height = height as usize;
    let first_x = radius + 1;
    let end_x = width - radius - 1;
    let mut horizontal_rows = vec![[0.0; 6]; window_length * width];
    let mut vertical_sums = vec![[0.0; 6]; width];

    for sample_y in 0..height {
        let ring_row = sample_y % window_length;
        let ring_start = ring_row * width;
        let previous_row = &mut horizontal_rows[ring_start..ring_start + width];

        if sample_y >= window_length {
            for (vertical, previous) in vertical_sums.iter_mut().zip(previous_row.iter()) {
                for component in 0..6 {
                    vertical[component] -= previous[component];
                }
            }
        }
        previous_row.fill([0.0; 6]);

        if sample_y > 0 && sample_y + 1 < height {
            let mut horizontal = [0.0; 6];
            for sample_x in 1..=radius * 2 + 1 {
                let product = flow_structure_at(reference, current, width, sample_x, sample_y);
                for component in 0..6 {
                    horizontal[component] += product[component];
                }
            }
            previous_row[first_x] = horizontal;

            for (x, row_sum) in previous_row
                .iter_mut()
                .enumerate()
                .take(end_x)
                .skip(first_x + 1)
            {
                let outgoing =
                    flow_structure_at(reference, current, width, x - radius - 1, sample_y);
                let incoming = flow_structure_at(reference, current, width, x + radius, sample_y);
                for component in 0..6 {
                    horizontal[component] -= outgoing[component];
                    horizontal[component] += incoming[component];
                }
                *row_sum = horizontal;
            }
        }

        for (vertical, horizontal) in vertical_sums.iter_mut().zip(previous_row.iter()) {
            for component in 0..6 {
                vertical[component] += horizontal[component];
            }
        }

        if sample_y < radius * 2 + 1 || sample_y + 1 >= height {
            continue;
        }
        let y = sample_y - radius;
        for x in first_x..end_x {
            let structure = vertical_sums[x];
            if flow_structure_needs_refinement(structure, width, height, window_length) {
                values[y * width + x] = direct_flow_at(reference, current, width, x, y, radius);
            } else {
                values[y * width + x] = solve_flow_structure(structure);
            }
        }
    }
}

fn flow_structure_at(
    reference: &[f32],
    current: &[f32],
    width: usize,
    x: usize,
    y: usize,
) -> FlowStructure {
    let center = y * width + x;
    let ix = (reference[center + 1] - reference[center - 1]) * 0.5;
    let iy = (reference[center + width] - reference[center - width]) * 0.5;
    let it = current[center] - reference[center];
    [
        ix * ix,
        ix * iy,
        iy * iy,
        ix * it,
        iy * it,
        ix * ix + iy * iy,
    ]
}

fn solve_flow_structure(structure: FlowStructure) -> DenseMotionVector {
    let [xx, xy, yy, xt, yt, gradient_energy] = structure;
    let determinant = xx * yy - xy * xy;
    if determinant <= 1.0e-6 {
        return DenseMotionVector::default();
    }
    let dx = (xy * yt - yy * xt) / determinant;
    let dy = (xy * xt - xx * yt) / determinant;
    let confidence = (determinant / (gradient_energy * gradient_energy + 1.0e-6)).clamp(0.0, 1.0);
    DenseMotionVector { dx, dy, confidence }
}

fn flow_structure_needs_refinement(
    structure: FlowStructure,
    width: usize,
    height: usize,
    window_length: usize,
) -> bool {
    let [xx, xy, yy, _, _, _] = structure;
    let determinant = xx * yy - xy * xy;
    let scale = xx.abs() * yy.abs() + xy.abs() * xy.abs();
    if scale == 0.0 {
        return false;
    }
    let operation_count = (2 * width + 2 * height + 4 * window_length + 16) as f32;
    let roundoff = (operation_count * f32::EPSILON).min(0.01);
    (determinant - 1.0e-6).abs() <= roundoff * scale
}

fn direct_flow_at(
    reference: &[f32],
    current: &[f32],
    width: usize,
    x: usize,
    y: usize,
    radius: usize,
) -> DenseMotionVector {
    solve_flow_structure(direct_flow_structure(
        reference, current, width, x, y, radius,
    ))
}

fn direct_flow_structure(
    reference: &[f32],
    current: &[f32],
    width: usize,
    x: usize,
    y: usize,
    radius: usize,
) -> FlowStructure {
    let mut structure = [0.0; 6];
    for sample_y in y - radius..=y + radius {
        for sample_x in x - radius..=x + radius {
            let product = flow_structure_at(reference, current, width, sample_x, sample_y);
            for component in 0..6 {
                structure[component] += product[component];
            }
        }
    }
    structure
}

#[derive(Clone, Copy)]
struct FlowRegion {
    x_start: u32,
    x_end: u32,
    y_start: u32,
    y_end: u32,
}

fn dense_optical_flow_region(
    reference: &[f32],
    current: &[f32],
    width: u32,
    height: u32,
    window_radius: u32,
    region: FlowRegion,
    values: &mut [DenseMotionVector],
) {
    let radius = window_radius as i32;
    let border = radius + 1;
    let start_x = region.x_start.max(border as u32) as i32;
    let end_x = region.x_end.min(width.saturating_sub(border as u32)) as i32;
    let start_y = region.y_start.max(border as u32) as i32;
    let end_y = region.y_end.min(height.saturating_sub(border as u32)) as i32;
    for y in start_y..end_y {
        for x in start_x..end_x {
            let mut xx = 0.0;
            let mut xy = 0.0;
            let mut yy = 0.0;
            let mut xt = 0.0;
            let mut yt = 0.0;
            let mut gradient_energy = 0.0;
            for offset_y in -radius..=radius {
                for offset_x in -radius..=radius {
                    let index = |sample_x: i32, sample_y: i32| {
                        (sample_y as u32 * width + sample_x as u32) as usize
                    };
                    let center = index(x + offset_x, y + offset_y);
                    let left = index(x + offset_x - 1, y + offset_y);
                    let right = index(x + offset_x + 1, y + offset_y);
                    let top = index(x + offset_x, y + offset_y - 1);
                    let bottom = index(x + offset_x, y + offset_y + 1);
                    let ix = (reference[right] - reference[left]) * 0.5;
                    let iy = (reference[bottom] - reference[top]) * 0.5;
                    let it = current[center] - reference[center];
                    xx += ix * ix;
                    xy += ix * iy;
                    yy += iy * iy;
                    xt += ix * it;
                    yt += iy * it;
                    gradient_energy += ix * ix + iy * iy;
                }
            }
            let determinant = xx * yy - xy * xy;
            if determinant <= 1.0e-6 {
                continue;
            }
            let dx = (xy * yt - yy * xt) / determinant;
            let dy = (xy * xt - xx * yt) / determinant;
            let confidence =
                (determinant / (gradient_energy * gradient_energy + 1.0e-6)).clamp(0.0, 1.0);
            values[(y as u32 * width + x as u32) as usize] =
                DenseMotionVector { dx, dy, confidence };
        }
    }
}

/// Estimates dense motion through a deterministic tiled Lucas–Kanade schedule.
///
/// Each tile writes only its core region. The tile halo must cover the optical-flow window and
/// the one-pixel gradient stencil, so a halo of at least `window_radius + 1` is required.
/// `border` describes how a backend should materialize missing halo samples; the host reference
/// does not sample outside the image because invalid border estimates have zero confidence.
pub fn dense_optical_flow_rgba8_tiled(
    reference: &[u8],
    current: &[u8],
    width: u32,
    height: u32,
    window_radius: u32,
    tile_shape: TileShape,
    _border: BorderPolicy,
) -> Result<DenseMotionField, MotionError> {
    let extent = Extent::new_2d(width, height);
    let expected = extent
        .element_count()
        .and_then(|pixels| pixels.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
        .ok_or(MotionError::ImageTooLarge)?;
    if reference.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: reference.len(),
        });
    }
    if current.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: current.len(),
        });
    }
    if window_radius == 0
        || width <= window_radius.saturating_mul(2).saturating_add(2)
        || height <= window_radius.saturating_mul(2).saturating_add(2)
        || tile_shape.halo < window_radius.saturating_add(1)
    {
        return Err(MotionError::InvalidFlowWindow);
    }
    let grid = TileGrid::new(extent, tile_shape).map_err(|_| MotionError::InvalidFlowWindow)?;
    let to_luminance = |pixels: &[u8]| {
        pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| {
                0.299 * pixel[0] as f32 + 0.587 * pixel[1] as f32 + 0.114 * pixel[2] as f32
            })
            .collect::<Vec<_>>()
    };
    let reference = to_luminance(reference);
    let current = to_luminance(current);
    let mut values = vec![DenseMotionVector::default(); (width * height) as usize];
    for coord in grid.tiles() {
        let window = grid
            .window(coord)
            .map_err(|_| MotionError::InvalidFlowWindow)?;
        dense_optical_flow_region(
            &reference,
            &current,
            width,
            height,
            window_radius,
            FlowRegion {
                x_start: window.core.x,
                x_end: window.core.x + window.core.width,
                y_start: window.core.y,
                y_end: window.core.y + window.core.height,
            },
            &mut values,
        );
    }
    Ok(DenseMotionField::new(width, height, values))
}

/// Builds a GPU Lucas–Kanade dense-flow estimate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseOpticalFlow {
    width: u32,
    height: u32,
    window_radius: u32,
}

impl DenseOpticalFlow {
    /// Creates a dense-flow plan for two RGBA8 frames.
    pub fn new(width: u32, height: u32, window_radius: u32) -> Result<Self, MotionError> {
        if window_radius == 0
            || width <= window_radius.saturating_mul(2).saturating_add(2)
            || height <= window_radius.saturating_mul(2).saturating_add(2)
        {
            return Err(MotionError::InvalidFlowWindow);
        }
        Ok(Self {
            width,
            height,
            window_radius,
        })
    }

    /// Adds the GPU dense-flow pass and returns an RGBA32Float `(dx, dy, confidence, 1)` image.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        reference: TextureId,
        current: TextureId,
    ) -> Result<TextureId, GraphError> {
        for texture in [reference, current] {
            let desc = graph
                .texture_desc(texture)
                .ok_or(GraphError::UnknownTexture { texture })?;
            if desc.dimension != ResourceDimension::D2
                || desc.format != PixelFormat::Rgba8
                || desc.extent.width != self.width
                || desc.extent.height != self.height
            {
                return Err(GraphError::UnsupportedTextureFormat { texture });
            }
        }
        let output = graph.create_texture(TextureDesc::rgba32_float_2d(
            self.width,
            self.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        let mut parameters = vec![0_u8; 16];
        parameters[0..4].copy_from_slice(&self.width.to_ne_bytes());
        parameters[4..8].copy_from_slice(&self.height.to_ne_bytes());
        parameters[8..12].copy_from_slice(&self.window_radius.to_ne_bytes());
        let workgroups = [self.width.div_ceil(16), self.height.div_ceil(16), 1];
        if self.window_radius >= 5 {
            let map_desc = TextureDesc::rgba32_float_2d(
                self.width,
                self.height,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            );
            let primary_map = graph.create_texture(map_desc)?;
            let secondary_map = graph.create_texture(map_desc)?;
            let primary_shader = ShaderId::new("motionforge.dense_optical_flow.horizontal_primary");
            let secondary_shader =
                ShaderId::new("motionforge.dense_optical_flow.horizontal_secondary");
            let vertical_shader = ShaderId::new("motionforge.dense_optical_flow.vertical_solve");
            graph.register_wgsl(
                primary_shader.clone(),
                DENSE_OPTICAL_FLOW_HORIZONTAL_PRIMARY_WGSL,
            )?;
            graph.register_wgsl(
                secondary_shader.clone(),
                DENSE_OPTICAL_FLOW_HORIZONTAL_SECONDARY_WGSL,
            )?;
            graph.register_wgsl(
                vertical_shader.clone(),
                DENSE_OPTICAL_FLOW_VERTICAL_SOLVE_WGSL,
            )?;
            graph.add_compute_pass(ComputePass {
                label: "dense optical flow horizontal primary moments".into(),
                shader: primary_shader,
                reads: vec![reference, current],
                writes: vec![primary_map],
                workgroups,
                parameters: parameters.clone(),
            })?;
            graph.add_compute_pass(ComputePass {
                label: "dense optical flow horizontal secondary moments".into(),
                shader: secondary_shader,
                reads: vec![reference, current],
                writes: vec![secondary_map],
                workgroups,
                parameters: parameters.clone(),
            })?;
            graph.add_compute_pass(ComputePass {
                label: "dense optical flow vertical solve".into(),
                shader: vertical_shader,
                reads: vec![primary_map, secondary_map],
                writes: vec![output],
                workgroups,
                parameters,
            })?;
        } else {
            let shader = ShaderId::new("motionforge.dense_optical_flow");
            graph.register_wgsl(shader.clone(), DENSE_OPTICAL_FLOW_WGSL)?;
            graph.add_compute_pass(ComputePass {
                label: "dense optical flow".into(),
                shader,
                reads: vec![reference, current],
                writes: vec![output],
                workgroups,
                parameters,
            })?;
        }
        Ok(output)
    }
}

/// A translation warp that samples the input at an integer offset from each output pixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TranslationWarp {
    /// Horizontal input sampling offset in pixels.
    pub dx: i32,
    /// Vertical input sampling offset in pixels.
    pub dy: i32,
}

/// A subpixel translation warp using bilinear sampling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BilinearTranslationWarp {
    /// Horizontal input sampling offset in pixels.
    pub dx: f32,
    /// Vertical input sampling offset in pixels.
    pub dy: f32,
}

impl BilinearTranslationWarp {
    /// Creates a bilinear translation warp with transparent black outside the input bounds.
    pub const fn new(dx: f32, dy: f32) -> Self {
        Self { dx, dy }
    }

    /// Encodes the warp as a single RGBA8 compute pass.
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
        let output = graph.create_texture(fluxen_core::TextureDesc::rgba8_2d(
            input_desc.extent.width,
            input_desc.extent.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        graph.register_wgsl(
            ShaderId::new("motionforge.warp.bilinear-translation"),
            WARP_BILINEAR_TRANSLATION_WGSL,
        )?;
        graph.add_compute_pass(ComputePass {
            label: "bilinear translation warp".into(),
            shader: ShaderId::new("motionforge.warp.bilinear-translation"),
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

    /// Serializes dimensions and floating-point offsets for the warp shader.
    pub fn parameters(self, extent: Extent) -> Vec<u8> {
        let mut bytes = vec![0_u8; 16];
        bytes[0..4].copy_from_slice(&extent.width.to_ne_bytes());
        bytes[4..8].copy_from_slice(&extent.height.to_ne_bytes());
        bytes[8..12].copy_from_slice(&self.dx.to_ne_bytes());
        bytes[12..16].copy_from_slice(&self.dy.to_ne_bytes());
        bytes
    }
}

/// Invalid dimensions or parameters for an affine sampling map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AffineWarpError {
    /// The input or output has an empty axis.
    InvalidExtent,
    /// A control is invalid or a coefficient cannot be represented as finite f32.
    InvalidTransform,
}

impl std::fmt::Display for AffineWarpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidExtent => f.write_str("Expected nonempty affine image dimensions"),
            Self::InvalidTransform => f.write_str("Invalid centered affine transform"),
        }
    }
}

impl std::error::Error for AffineWarpError {}

/// A subpixel affine warp using a 2x3 output-to-input transform matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AffineWarp {
    /// First row of the transform: input x from output x and y, plus translation.
    pub x: [f32; 3],
    /// Second row of the transform: input y from output x and y, plus translation.
    pub y: [f32; 3],
}

impl AffineWarp {
    /// Creates an affine warp from two rows of an output-to-input matrix.
    pub const fn new(x: [f32; 3], y: [f32; 3]) -> Self {
        Self { x, y }
    }

    /// Creates an identity transform that preserves the input image.
    pub const fn identity() -> Self {
        Self {
            x: [1.0, 0.0, 0.0],
            y: [0.0, 1.0, 0.0],
        }
    }

    /// Invert a forward displacement in pixels, positive right and down.
    ///
    /// # Errors
    ///
    /// Returns [AffineWarpError::InvalidTransform] for a nonfinite displacement.
    pub fn from_translation([dx, dy]: [f32; 2]) -> Result<Self, AffineWarpError> {
        if !dx.is_finite() || !dy.is_finite() {
            return Err(AffineWarpError::InvalidTransform);
        }
        Ok(Self::new([1., 0., -dx], [0., 1., -dy]))
    }

    /// Sample an integer crop from a signed input origin.
    ///
    /// The first output center maps to the supplied input index, rounded to f32.
    /// Supply the target dimensions separately to [Self::add_to_graph_with_extent].
    pub fn crop([x, y]: [i32; 2]) -> Self {
        Self::new([1., 0., x as f32], [0., 1., y as f32])
    }

    /// Invert a forward scale, clockwise rotation and translation on one image grid.
    ///
    /// Supply [width, height] and a translation in pixels, positive right and down.
    /// The first pixel center is (0, 0). Scale and rotate about the midpoint of
    /// the first and last centers, then translate. Quarter turns use exact axes.
    ///
    /// # Errors
    ///
    /// Reject empty axes, nonfinite controls, nonpositive scale or nonfinite
    /// coefficients after narrowing to f32.
    pub fn from_centered_transform(
        [width, height]: [u32; 2],
        [x, y]: [f32; 2],
        scale: f32,
        degrees: f32,
    ) -> Result<Self, AffineWarpError> {
        if width == 0 || height == 0 {
            return Err(AffineWarpError::InvalidExtent);
        }
        if scale <= 0. || ![x, y, scale, degrees].iter().all(|v| v.is_finite()) {
            return Err(AffineWarpError::InvalidTransform);
        }
        let cx = f64::from(width - 1) / 2.;
        let cy = f64::from(height - 1) / 2.;
        let dx = cx + f64::from(x);
        let dy = cy + f64::from(y);
        let (sin, cos) = match f64::from(degrees).rem_euclid(360.) {
            0. => (0., 1.),
            90. => (1., 0.),
            180. => (0., -1.),
            270. => (-1., 0.),
            angle => angle.to_radians().sin_cos(),
        };
        let c = cos / f64::from(scale);
        let s = sin / f64::from(scale);
        let warp = Self::new(
            [c as f32, s as f32, (cx - c * dx - s * dy) as f32],
            [-s as f32, c as f32, (cy + s * dx - c * dy) as f32],
        );
        if !warp.x.iter().chain(&warp.y).all(|v| v.is_finite()) {
            return Err(AffineWarpError::InvalidTransform);
        }
        Ok(warp)
    }

    /// Align the first and last pixel centers independently on each axis.
    ///
    /// Supply input and output [width, height]. A singleton destination samples
    /// the source midpoint. A singleton source repeats its only center. Use
    /// [Self::add_to_graph_with_extent] with the same output size.
    ///
    /// # Errors
    ///
    /// Reject an empty axis in either image.
    pub fn reformat(input: [u32; 2], output: [u32; 2]) -> Result<Self, AffineWarpError> {
        fn axis(source: u32, target: u32) -> (f32, f32) {
            let span = (source - 1) as f32;
            if target == 1 {
                (0., span / 2.)
            } else {
                (span / (target - 1) as f32, 0.)
            }
        }
        if input.contains(&0) || output.contains(&0) {
            return Err(AffineWarpError::InvalidExtent);
        }
        let (sx, x) = axis(input[0], output[0]);
        let (sy, y) = axis(input[1], output[1]);
        Ok(Self::new([sx, 0., x], [0., sy, y]))
    }

    /// Encodes the warp as a single RGBA8 compute pass.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, GraphError> {
        let input_desc = graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        self.add_to_graph_with_extent(graph, input, input_desc.extent)
    }

    /// Encodes an affine warp into a graph with an explicit output extent.
    ///
    /// The transform maps output pixel coordinates to input pixel coordinates. This allows
    /// callers to crop during the warp without creating a full-size intermediate texture.
    pub fn add_to_graph_with_extent(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
        output_extent: Extent,
    ) -> Result<TextureId, GraphError> {
        let input_desc = graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        if input_desc.dimension != ResourceDimension::D2 || input_desc.format != PixelFormat::Rgba8
        {
            return Err(GraphError::UnsupportedTextureFormat { texture: input });
        }
        let output = graph.create_texture(fluxen_core::TextureDesc::rgba8_2d(
            output_extent.width,
            output_extent.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        graph.register_wgsl(ShaderId::new("motionforge.warp.affine"), WARP_AFFINE_WGSL)?;
        graph.add_compute_pass(ComputePass {
            label: "affine warp".into(),
            shader: ShaderId::new("motionforge.warp.affine"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [
                output_extent.width.div_ceil(16),
                output_extent.height.div_ceil(16),
                1,
            ],
            parameters: self.parameters_with_extents(input_desc.extent, output_extent),
        })?;
        Ok(output)
    }

    /// Serializes matching input/output dimensions and the 2x3 output-to-input matrix.
    pub fn parameters(self, extent: Extent) -> Vec<u8> {
        self.parameters_with_extents(extent, extent)
    }

    fn parameters_with_extents(self, input_extent: Extent, output_extent: Extent) -> Vec<u8> {
        let mut bytes = vec![0_u8; 40];
        bytes[0..4].copy_from_slice(&input_extent.width.to_ne_bytes());
        bytes[4..8].copy_from_slice(&input_extent.height.to_ne_bytes());
        bytes[8..12].copy_from_slice(&output_extent.width.to_ne_bytes());
        bytes[12..16].copy_from_slice(&output_extent.height.to_ne_bytes());
        for (index, value) in self.x.into_iter().chain(self.y).enumerate() {
            let start = 16 + index * 4;
            bytes[start..start + 4].copy_from_slice(&value.to_ne_bytes());
        }
        bytes
    }
}

/// A projective warp using a 3x3 output-to-input homography matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjectiveWarp {
    /// Homography coefficients in row-major order.
    pub matrix: [f32; 9],
}

impl ProjectiveWarp {
    /// Creates a projective warp after rejecting non-finite or singular coefficients.
    pub fn new(matrix: [f32; 9]) -> Result<Self, MotionError> {
        let warp = Self { matrix };
        warp.validate()?;
        Ok(warp)
    }

    /// Creates the identity projective transform.
    pub const fn identity() -> Self {
        Self {
            matrix: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        }
    }

    fn validate(self) -> Result<(), MotionError> {
        if self.matrix.iter().any(|value| !value.is_finite()) {
            return Err(MotionError::InvalidTransform);
        }
        if self.determinant().abs() <= f32::EPSILON {
            return Err(MotionError::InvalidTransform);
        }
        Ok(())
    }

    pub(super) fn determinant(self) -> f32 {
        let [a, b, c, d, e, f, g, h, i] = self.matrix;
        a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    }

    /// Encodes the projective warp as a single RGBA8 compute pass.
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
        let output = graph.create_texture(fluxen_core::TextureDesc::rgba8_2d(
            input_desc.extent.width,
            input_desc.extent.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        graph.register_wgsl(
            ShaderId::new("motionforge.warp.projective"),
            WARP_PROJECTIVE_WGSL,
        )?;
        graph.add_compute_pass(ComputePass {
            label: "projective warp".into(),
            shader: ShaderId::new("motionforge.warp.projective"),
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

    /// Serializes dimensions and the row-major homography for the warp shader.
    pub fn parameters(self, extent: Extent) -> Vec<u8> {
        let mut bytes = vec![0_u8; 48];
        bytes[0..4].copy_from_slice(&extent.width.to_ne_bytes());
        bytes[4..8].copy_from_slice(&extent.height.to_ne_bytes());
        for (index, value) in self.matrix.into_iter().enumerate() {
            let start = 8 + index * 4;
            bytes[start..start + 4].copy_from_slice(&value.to_ne_bytes());
        }
        bytes
    }
}

impl TranslationWarp {
    /// Creates a translation warp with transparent black outside the input bounds.
    pub const fn new(dx: i32, dy: i32) -> Self {
        Self { dx, dy }
    }

    /// Encodes the warp as a single RGBA8 compute pass.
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
        let output = graph.create_texture(fluxen_core::TextureDesc::rgba8_2d(
            input_desc.extent.width,
            input_desc.extent.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        graph.register_wgsl(
            ShaderId::new("motionforge.warp.translation"),
            WARP_TRANSLATION_WGSL,
        )?;
        graph.add_compute_pass(ComputePass {
            label: "translation warp".into(),
            shader: ShaderId::new("motionforge.warp.translation"),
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

    /// Serializes dimensions and integer offsets for the warp shader.
    pub fn parameters(self, extent: Extent) -> Vec<u8> {
        let mut bytes = vec![0_u8; 16];
        bytes[0..4].copy_from_slice(&extent.width.to_ne_bytes());
        bytes[4..8].copy_from_slice(&extent.height.to_ne_bytes());
        bytes[8..12].copy_from_slice(&self.dx.to_ne_bytes());
        bytes[12..16].copy_from_slice(&self.dy.to_ne_bytes());
        bytes
    }
}

/// Applies an integer translation warp to packed RGBA8 pixels on the host.
pub fn warp_rgba8_translation(
    input: &[u8],
    width: u32,
    height: u32,
    warp: TranslationWarp,
) -> Result<Vec<u8>, MotionError> {
    let extent = Extent::new_2d(width, height);
    let expected = extent
        .element_count()
        .and_then(|pixels| pixels.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
        .ok_or(MotionError::ImageTooLarge)?;
    if input.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: input.len(),
        });
    }
    let mut output = vec![0_u8; input.len()];
    for y in 0..height {
        for x in 0..width {
            let source_x = x as i64 + i64::from(warp.dx);
            let source_y = y as i64 + i64::from(warp.dy);
            if source_x < 0
                || source_x >= i64::from(width)
                || source_y < 0
                || source_y >= i64::from(height)
            {
                continue;
            }
            let source = (source_y as u32 * width + source_x as u32) as usize * 4;
            let destination = (y * width + x) as usize * 4;
            output[destination..destination + 4].copy_from_slice(&input[source..source + 4]);
        }
    }
    Ok(output)
}

/// Applies a subpixel bilinear translation warp to packed RGBA8 pixels on the host.
pub fn warp_rgba8_bilinear_translation(
    input: &[u8],
    width: u32,
    height: u32,
    warp: BilinearTranslationWarp,
) -> Result<Vec<u8>, MotionError> {
    let extent = Extent::new_2d(width, height);
    let expected = extent
        .element_count()
        .and_then(|pixels| pixels.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
        .ok_or(MotionError::ImageTooLarge)?;
    if input.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: input.len(),
        });
    }
    let mut output = vec![0_u8; input.len()];
    for y in 0..height {
        for x in 0..width {
            let source_x = x as f32 + warp.dx;
            let source_y = y as f32 + warp.dy;
            let base_x = source_x.floor() as i64;
            let base_y = source_y.floor() as i64;
            let weight_x = source_x - base_x as f32;
            let weight_y = source_y - base_y as f32;
            let destination = (y * width + x) as usize * 4;
            for channel in 0..4 {
                let value = bilinear_sample_channel(
                    input,
                    width,
                    height,
                    [base_x, base_y],
                    [weight_x, weight_y],
                    channel,
                );
                output[destination + channel] = (value.clamp(0.0, 255.0) + 0.5) as u8;
            }
        }
    }
    Ok(output)
}

/// Applies a subpixel affine warp to packed RGBA8 pixels on the host.
pub fn warp_rgba8_affine(
    input: &[u8],
    width: u32,
    height: u32,
    warp: AffineWarp,
) -> Result<Vec<u8>, MotionError> {
    warp_rgba8_affine_to_extent(input, width, height, width, height, warp)
}

/// Applies an affine warp into a separately sized RGBA8 output image on the host.
///
/// The transform maps output pixel coordinates to input pixel coordinates. Samples outside
/// the source image are transparent black.
pub fn warp_rgba8_affine_to_extent(
    input: &[u8],
    input_width: u32,
    input_height: u32,
    output_width: u32,
    output_height: u32,
    warp: AffineWarp,
) -> Result<Vec<u8>, MotionError> {
    let input_extent = Extent::new_2d(input_width, input_height);
    let output_extent = Extent::new_2d(output_width, output_height);
    let expected = input_extent
        .element_count()
        .and_then(|pixels| pixels.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
        .ok_or(MotionError::ImageTooLarge)?;
    if input.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: input.len(),
        });
    }
    let output_len = output_extent
        .element_count()
        .and_then(|pixels| pixels.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
        .ok_or(MotionError::ImageTooLarge)?;
    let mut output = vec![0_u8; output_len];
    for y in 0..output_height {
        for x in 0..output_width {
            let source_x = warp.x[0] * x as f32 + warp.x[1] * y as f32 + warp.x[2];
            let source_y = warp.y[0] * x as f32 + warp.y[1] * y as f32 + warp.y[2];
            let base_x = source_x.floor() as i64;
            let base_y = source_y.floor() as i64;
            let weight_x = source_x - base_x as f32;
            let weight_y = source_y - base_y as f32;
            let destination = (y * output_width + x) as usize * 4;
            for channel in 0..4 {
                let value = bilinear_sample_channel(
                    input,
                    input_width,
                    input_height,
                    [base_x, base_y],
                    [weight_x, weight_y],
                    channel,
                );
                output[destination + channel] = (value.clamp(0.0, 255.0) + 0.5) as u8;
            }
        }
    }
    Ok(output)
}

/// Applies a projective homography warp to packed RGBA8 pixels on the host.
pub fn warp_rgba8_projective(
    input: &[u8],
    width: u32,
    height: u32,
    warp: ProjectiveWarp,
) -> Result<Vec<u8>, MotionError> {
    warp.validate()?;
    let extent = Extent::new_2d(width, height);
    let expected = extent
        .element_count()
        .and_then(|pixels| pixels.checked_mul(PixelFormat::Rgba8.bytes_per_texel()))
        .ok_or(MotionError::ImageTooLarge)?;
    if input.len() != expected {
        return Err(MotionError::InputLength {
            expected,
            actual: input.len(),
        });
    }
    let mut output = vec![0_u8; input.len()];
    for y in 0..height {
        for x in 0..width {
            let denominator =
                warp.matrix[6] * x as f32 + warp.matrix[7] * y as f32 + warp.matrix[8];
            let destination = (y * width + x) as usize * 4;
            if denominator.abs() <= f32::EPSILON {
                continue;
            }
            let source_x = (warp.matrix[0] * x as f32 + warp.matrix[1] * y as f32 + warp.matrix[2])
                / denominator;
            let source_y = (warp.matrix[3] * x as f32 + warp.matrix[4] * y as f32 + warp.matrix[5])
                / denominator;
            let base_x = source_x.floor() as i64;
            let base_y = source_y.floor() as i64;
            let weights = [source_x - base_x as f32, source_y - base_y as f32];
            for channel in 0..4 {
                let value = bilinear_sample_channel(
                    input,
                    width,
                    height,
                    [base_x, base_y],
                    weights,
                    channel,
                );
                output[destination + channel] = (value.clamp(0.0, 255.0) + 0.5) as u8;
            }
        }
    }
    Ok(output)
}

fn bilinear_sample_channel(
    input: &[u8],
    width: u32,
    height: u32,
    base: [i64; 2],
    weights: [f32; 2],
    channel: usize,
) -> f32 {
    // A base of -1 still has a visible neighbor. Reject saturated bases before adding one.
    if !(-1..i64::from(width)).contains(&base[0]) || !(-1..i64::from(height)).contains(&base[1]) {
        return 0.0;
    }
    let top_left = sample_rgba8(input, width, height, base[0], base[1], channel);
    let top_right = sample_rgba8(input, width, height, base[0] + 1, base[1], channel);
    let bottom_left = sample_rgba8(input, width, height, base[0], base[1] + 1, channel);
    let bottom_right = sample_rgba8(input, width, height, base[0] + 1, base[1] + 1, channel);
    let top = top_left.mul_add(1.0 - weights[0], top_right * weights[0]);
    let bottom = bottom_left.mul_add(1.0 - weights[0], bottom_right * weights[0]);
    top.mul_add(1.0 - weights[1], bottom * weights[1])
}

fn sample_rgba8(input: &[u8], width: u32, height: u32, x: i64, y: i64, channel: usize) -> f32 {
    if x < 0 || y < 0 || x >= i64::from(width) || y >= i64::from(height) {
        return 0.0;
    }
    input[(y as u32 * width + x as u32) as usize * 4 + channel] as f32
}
