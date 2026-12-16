use motionforge::ChannelRole;
use motionforge::algorithms::Bloom;
use motionforge::graph::{BloomNode, Pass, RenderGraph, TextureCopyNode, TextureId};
use motionforge::prelude::{
    AlphaMode, ColorMetadata, ColorSpace, Extent, ImageDesc, ImageKind, PixelFormat, TextureDesc,
    TextureUsage,
};

fn image_desc(width: u32, height: u32) -> ImageDesc {
    ImageDesc::new(
        TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
        ),
        ImageKind::Color,
        ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
        vec![
            ChannelRole::Red,
            ChannelRole::Green,
            ChannelRole::Blue,
            ChannelRole::Alpha,
        ],
    )
    .unwrap()
}

fn compose(desc: &ImageDesc, config: Bloom) -> (RenderGraph, TextureId, TextureId, TextureId) {
    let mut graph = RenderGraph::new();
    let input = graph.import_image(desc.clone()).unwrap();
    let copied = graph.attach(TextureCopyNode::new(input)).unwrap();
    let result = graph.attach(BloomNode::new(copied, config)).unwrap();
    (graph, input, copied, result)
}

#[test]
fn bloom_rejects_out_of_range_and_nonfinite_configuration() {
    for radius in [0, 1, 33, u32::MAX] {
        assert!(
            Bloom::new(radius, 1.0, 0.4, 0.2).is_err(),
            "radius {radius}"
        );
    }
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01] {
        assert!(Bloom::new(4, value, 0.4, 0.2).is_err(), "intensity {value}");
        assert!(Bloom::new(4, 1.0, value, 0.2).is_err(), "threshold {value}");
        assert!(Bloom::new(4, 1.0, 0.4, value).is_err(), "knee {value}");
    }
    assert!(Bloom::new(4, 16.01, 0.4, 0.2).is_err());
    assert!(Bloom::new(4, 1.0, 1.01, 0.2).is_err());
    assert!(Bloom::new(4, 1.0, 0.4, 1.01).is_err());
    assert!(Bloom::new(2, 0.0, 0.0, 0.0).is_ok());
    assert!(Bloom::new(32, 16.0, 1.0, 1.0).is_ok());
}

#[test]
fn bloom_composes_a_ceil_half_float_pyramid_and_returns_the_original_image_contract() {
    let desc = image_desc(17, 13);
    let (graph, input, copied, result) = compose(&desc, Bloom::new(4, 1.25, 0.45, 0.2).unwrap());
    let result_image = graph
        .image_desc(result)
        .expect("Bloom must preserve metadata");
    assert_eq!(result_image.color, desc.color);
    assert_eq!(result_image.kind, desc.kind);
    assert_eq!(result_image.channels, desc.channels);
    assert_eq!(result_image.texture.format, PixelFormat::Rgba8);
    assert_eq!(result_image.texture.extent, desc.texture.extent);

    let plan = graph.finish().unwrap();
    assert!(matches!(
        plan.passes().first(),
        Some(Pass::CopyTexture { source, destination }) if *source == input && *destination == copied
    ));
    let texture = |id| {
        plan.textures()
            .iter()
            .find(|resource| resource.id == id)
            .unwrap()
            .desc
    };
    let passes: Vec<_> = plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            Pass::Compute(pass) => Some(pass),
            _ => None,
        })
        .collect();
    assert!(
        plan.textures().iter().all(|resource| {
            resource.desc.format != PixelFormat::Rgba32Float
                || resource.desc.extent != desc.texture.extent
        }),
        "first extraction and last upsample should not materialize full-size float textures"
    );

    let mut parent = copied;
    let mut bands = Vec::new();
    for (level, (width, height)) in [(9, 7), (5, 4), (3, 2)].into_iter().enumerate() {
        let extent = Extent::new_2d(width, height);
        let downsample = passes
            .iter()
            .find(|pass| {
                pass.reads == [parent]
                    && pass.writes.len() == 1
                    && texture(pass.writes[0]).extent == extent
            })
            .unwrap_or_else(|| {
                panic!("Bloom must downsample from the unblurred parent at level {level}")
            });
        let raw_band = downsample.writes[0];
        assert_eq!(texture(raw_band).format, PixelFormat::Rgba32Float);
        assert_eq!(downsample.workgroups, [1, 1, 1]);

        let horizontal = passes
            .iter()
            .find(|pass| {
                pass.shader.as_str() == "motionforge.gaussian.horizontal"
                    && pass.reads == [raw_band]
            })
            .unwrap_or_else(|| panic!("missing Bloom horizontal blur at level {level}"));
        let vertical = passes
            .iter()
            .find(|pass| {
                pass.shader.as_str() == "motionforge.gaussian.vertical"
                    && pass.reads == horizontal.writes
            })
            .unwrap_or_else(|| panic!("missing Bloom vertical blur at level {level}"));
        for pass in [horizontal, vertical] {
            assert_eq!(texture(pass.writes[0]).extent, extent);
            assert_eq!(texture(pass.writes[0]).format, PixelFormat::Rgba32Float);
            assert_eq!(pass.workgroups, [1, 1, 1]);
            let uniform_words: Vec<_> = pass
                .parameters
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .take(3)
                .map(u32::from_ne_bytes)
                .collect();
            assert_eq!(
                uniform_words,
                [width, height, 2],
                "Gaussian dimensions and radius at level {level}"
            );
        }
        bands.push(vertical.writes[0]);
        parent = raw_band;
    }
    assert_eq!(
        passes
            .iter()
            .filter(|pass| pass.shader.as_str() == "motionforge.gaussian.vertical")
            .count(),
        bands.len(),
        "configured radius four should produce three blur bands"
    );
    let composite = passes
        .iter()
        .find(|pass| pass.writes == [result])
        .expect("Bloom composite");
    assert!(composite.reads.contains(&copied));
    assert_eq!(
        composite.reads.len(),
        2,
        "preserve original coverage and reconstructed bloom"
    );
    let mut reconstruction = bands.pop().unwrap();
    for band in bands.into_iter().rev() {
        let combine = passes
            .iter()
            .find(|pass| {
                pass.reads.len() == 2
                    && pass.reads.contains(&band)
                    && pass.reads.contains(&reconstruction)
            })
            .expect("coarser bloom must reach the next finer band");
        assert_eq!(combine.writes.len(), 1);
        assert_eq!(texture(combine.writes[0]).extent, texture(band).extent);
        assert_eq!(texture(combine.writes[0]).format, PixelFormat::Rgba32Float);
        reconstruction = combine.writes[0];
    }
    assert!(composite.reads.contains(&reconstruction));
    assert_eq!(composite.workgroups, [2, 1, 1]);
}

#[cfg(feature = "wgpu")]
mod gpu_oracle {
    use super::*;
    use motionforge::graph::{
        GraphInputs, GraphOutputs, GraphSessionInput, InputBinding, InputResource, OutputBinding,
        OutputResource,
    };
    use motionforge::prelude::{FrameDesc, Timestamp};
    use motionforge::wgpu::WgpuBackendError;
    use motionforge::{GraphOutputValue, GraphSession, ProcessingSessionError};

    #[derive(Clone, Copy)]
    struct Settings {
        radius: u32,
        intensity: f32,
        threshold: f32,
        knee: f32,
    }

    struct RgbImage {
        width: usize,
        height: usize,
        pixels: Vec<[f64; 3]>,
    }

    impl RgbImage {
        fn from_pixels(
            width: usize,
            height: usize,
            mut pixel: impl FnMut(usize, usize) -> [f64; 3],
        ) -> Self {
            let mut pixels = Vec::with_capacity(width * height);
            for y in 0..height {
                for x in 0..width {
                    pixels.push(pixel(x, y));
                }
            }
            Self {
                width,
                height,
                pixels,
            }
        }

        fn clamped(&self, x: isize, y: isize) -> [f64; 3] {
            let x = x.clamp(0, self.width as isize - 1) as usize;
            let y = y.clamp(0, self.height as isize - 1) as usize;
            self.pixels[y * self.width + x]
        }

        fn area_half(&self) -> Self {
            Self::from_pixels(self.width.div_ceil(2), self.height.div_ceil(2), |x, y| {
                let x = (2 * x) as isize;
                let y = (2 * y) as isize;
                let corners = [
                    self.clamped(x, y),
                    self.clamped(x + 1, y),
                    self.clamped(x, y + 1),
                    self.clamped(x + 1, y + 1),
                ];
                std::array::from_fn(|channel| {
                    corners.iter().map(|pixel| pixel[channel]).sum::<f64>() / 4.0
                })
            })
        }

        fn gaussian(&self) -> Self {
            Self::from_pixels(self.width, self.height, |x, y| {
                let mut weighted = [0.0; 3];
                let mut weight_sum = 0.0;
                // Direct two-dimensional convolution, independent of the separable GPU lowering.
                for dy in -2_isize..=2 {
                    for dx in -2_isize..=2 {
                        let weight = (-((dx * dx + dy * dy) as f64) / 2.0).exp();
                        let sample = self.clamped(x as isize + dx, y as isize + dy);
                        for (sum, sample) in weighted.iter_mut().zip(sample) {
                            *sum += weight * sample;
                        }
                        weight_sum += weight;
                    }
                }
                weighted.map(|sum| sum / weight_sum)
            })
        }

        fn restore(&self, x: usize, y: usize) -> [f64; 3] {
            let child_x = (x as f64 + 0.5) / 2.0 - 0.5;
            let child_y = (y as f64 + 0.5) / 2.0 - 0.5;
            let left = child_x.floor() as isize;
            let top = child_y.floor() as isize;
            let wx = child_x - child_x.floor();
            let wy = child_y - child_y.floor();
            let top_left = self.clamped(left, top);
            let top_right = self.clamped(left + 1, top);
            let bottom_left = self.clamped(left, top + 1);
            let bottom_right = self.clamped(left + 1, top + 1);
            std::array::from_fn(|channel| {
                let upper = (1.0 - wx) * top_left[channel] + wx * top_right[channel];
                let lower = (1.0 - wx) * bottom_left[channel] + wx * bottom_right[channel];
                (1.0 - wy) * upper + wy * lower
            })
        }
    }

    fn linear(byte: u8) -> f64 {
        let signal = f64::from(byte) / 255.0;
        if signal <= 0.04045 {
            signal / 12.92
        } else {
            ((signal + 0.055) / 1.055).powf(2.4)
        }
    }

    fn encoded(value: f64) -> u8 {
        let value = value.clamp(0.0, 1.0);
        let signal = if value <= 0.0031308 {
            value * 12.92
        } else {
            1.055 * value.powf(1.0 / 2.4) - 0.055
        };
        (signal * 255.0).round() as u8
    }

    fn reference(input: &[u8], width: u32, height: u32, settings: Settings) -> Vec<u8> {
        if settings.intensity == 0.0 {
            return input.to_vec();
        }
        let (width, height) = (width as usize, height as usize);
        let threshold = f64::from(settings.threshold);
        let knee = f64::from(settings.knee);
        let emission = RgbImage::from_pixels(width, height, |x, y| {
            let offset = (y * width + x) * 4;
            let pixel = &input[offset..offset + 4];
            let rgb = [linear(pixel[0]), linear(pixel[1]), linear(pixel[2])];
            let luminance = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
            let above = luminance - threshold;
            let selected = if knee > 0.0 && above > -knee && above < knee {
                (above + knee).powi(2) / (4.0 * knee)
            } else {
                above.max(0.0)
            };
            let scale = if luminance > 0.0 {
                selected / luminance * (f64::from(pixel[3]) / 255.0)
            } else {
                0.0
            };
            rgb.map(|channel| channel * scale)
        });

        let mut band = emission.area_half();
        let mut blurred_bands = Vec::new();
        for _ in 0..=settings.radius.ilog2() {
            blurred_bands.push(band.gaussian());
            if band.width == 1 && band.height == 1 {
                break;
            }
            band = band.area_half();
        }

        let scale = f64::from(settings.intensity) / blurred_bands.len() as f64;
        let mut reconstructed = blurred_bands.pop().unwrap();
        for band in blurred_bands.into_iter().rev() {
            reconstructed = RgbImage::from_pixels(band.width, band.height, |x, y| {
                let parent = band.pixels[y * band.width + x];
                let child = reconstructed.restore(x, y);
                std::array::from_fn(|channel| parent[channel] + child[channel])
            });
        }
        let mut result = input.to_vec();
        for (index, (source, destination)) in input
            .as_chunks::<4>()
            .0
            .iter()
            .zip(result.as_chunks_mut::<4>().0)
            .enumerate()
        {
            if source[3] == 0 {
                continue;
            }
            let halo = reconstructed.restore(index % width, index / width);
            for channel in 0..3 {
                destination[channel] = encoded(linear(source[channel]) + scale * halo[channel]);
            }
        }
        result
    }

    fn render(width: u32, height: u32, pixels: &[u8], settings: Settings) -> Option<Vec<u8>> {
        let desc = image_desc(width, height);
        let config = Bloom::new(
            settings.radius,
            settings.intensity,
            settings.threshold,
            settings.knee,
        )
        .unwrap();
        let (graph, input, _, output) = compose(&desc, config);
        let output_desc = graph.texture_desc(output).unwrap();
        let inputs = GraphInputs::try_new(vec![InputBinding::new(
            "source",
            InputResource::Texture(input),
        )])
        .unwrap();
        let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
            "bloom",
            OutputResource::Texture(output),
        )])
        .unwrap();
        let mut session = match GraphSession::new_with_inputs(graph, inputs, "source", outputs, 1) {
            Ok(session) => session,
            Err(ProcessingSessionError::Backend(WgpuBackendError::Context(error)))
                if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") =>
            {
                eprintln!("skipping Bloom execution: no wgpu context: {error}");
                return None;
            }
            Err(error) => panic!("Bloom GraphSession setup failed for {width}×{height}: {error}"),
        };
        let frame = FrameDesc {
            image: desc.texture,
            color: desc.color,
            timestamp: Timestamp(0.625),
            index: 15,
        };
        session
            .submit_inputs(
                frame,
                &[GraphSessionInput {
                    name: "source",
                    pixels,
                }],
            )
            .unwrap();
        loop {
            let Some(batch) = session.poll_outputs_completed().unwrap() else {
                std::thread::yield_now();
                continue;
            };
            assert_eq!(batch.descriptor.index, frame.index);
            assert_eq!(batch.descriptor.timestamp, frame.timestamp);
            assert_eq!(batch.descriptor.color, frame.color);
            let mut outputs = batch.outputs.into_iter();
            let output = outputs.next().expect("Bloom output");
            assert!(outputs.next().is_none());
            assert_eq!(output.name, "bloom");
            let GraphOutputValue::Texture { descriptor, pixels } = output.value else {
                panic!("Bloom must return its full RGBA8 output texture");
            };
            assert_eq!(descriptor, output_desc);
            return Some(pixels);
        }
    }

    fn assert_pixels(input: &[u8], actual: &[u8], expected: &[u8], label: &str) {
        assert_eq!(actual.len(), input.len(), "{label} packed byte length");
        for (index, ((source, actual), expected)) in input
            .as_chunks::<4>()
            .0
            .iter()
            .zip(actual.as_chunks::<4>().0)
            .zip(expected.as_chunks::<4>().0)
            .enumerate()
        {
            assert_eq!(actual[3], source[3], "{label} alpha at pixel {index}");
            for channel in 0..3 {
                let tolerance = if source[3] == 0 { 0 } else { 2 };
                assert!(
                    actual[channel].abs_diff(expected[channel]) <= tolerance,
                    "{label} pixel {index} channel {channel}: GPU={}, CPU={}, tolerance={tolerance}",
                    actual[channel],
                    expected[channel],
                );
            }
        }
    }

    #[test]
    fn bloom_matches_odd_pyramid_with_soft_knee_and_hard_threshold() {
        let (width, height) = (17, 13);
        let input: Vec<u8> = (0..height)
            .flat_map(|y| {
                (0..width).flat_map(move |x| match (x, y) {
                    (0..=1, 0..=1) => [251, 244, 208, 255],
                    (5, 5) => [241, 225, 177, 140],
                    (12..=14, 7..=9) => [173, 173, 173, 255],
                    (16, 12) => [246, 248, 255, 0],
                    _ => [0, 0, 0, 255],
                })
            })
            .collect();
        let soft = Settings {
            radius: 4,
            intensity: 1.5,
            threshold: 0.45,
            knee: 0.2,
        };
        let hard = Settings { knee: 0.0, ..soft };
        let Some(soft_actual) = render(width, height, &input, soft) else {
            return;
        };
        let hard_actual =
            render(width, height, &input, hard).expect("wgpu context already initialized");
        assert_pixels(
            &input,
            &soft_actual,
            &reference(&input, width, height, soft),
            "17×13 soft knee",
        );
        assert_pixels(
            &input,
            &hard_actual,
            &reference(&input, width, height, hard),
            "17×13 hard threshold",
        );
        let outside_faint_seed = (8 * width as usize + 15) * 4;
        assert!(
            soft_actual[outside_faint_seed] > hard_actual[outside_faint_seed],
            "soft knee must spread below-threshold light"
        );
    }

    #[test]
    fn bloom_caps_pyramid_on_tiny_input_and_zero_intensity_is_exact() {
        let input = [220, 200, 145, 127];
        let settings = Settings {
            radius: 32,
            intensity: 1.0,
            threshold: 0.2,
            knee: 0.1,
        };
        let Some(actual) = render(1, 1, &input, settings) else {
            return;
        };
        assert_pixels(
            &input,
            &actual,
            &reference(&input, 1, 1, settings),
            "1×1 maximum radius",
        );
        assert_ne!(actual, input);
        let identity = Settings {
            intensity: 0.0,
            ..settings
        };
        assert_eq!(
            render(1, 1, &input, identity).unwrap(),
            input,
            "zero intensity is exact"
        );
    }
}
