use motionforge::ChannelRole;
use motionforge::algorithms::{Glow, GlowMode};
use motionforge::graph::{GlowNode, Pass, RenderGraph, TextureCopyNode, TextureId};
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

fn compose_glow(desc: &ImageDesc, config: Glow) -> (RenderGraph, TextureId, TextureId, TextureId) {
    let mut graph = RenderGraph::new();
    let input = graph.import_image(desc.clone()).unwrap();
    let extent = desc.texture.extent;
    graph
        .add_upload(input, vec![0; (extent.width * extent.height * 4) as usize])
        .unwrap();
    let copied = graph.attach(TextureCopyNode::new(input)).unwrap();
    let output = graph.attach(GlowNode::new(copied, config)).unwrap();
    (graph, input, copied, output)
}

#[test]
fn glow_validates_radius_intensity_and_luminance_gate() {
    for radius in [0, 32, u32::MAX] {
        assert!(Glow::new(radius, 1.0, None, GlowMode::Add).is_err());
    }
    for intensity in [-0.01, 16.01, f32::NAN, f32::INFINITY] {
        assert!(Glow::new(3, intensity, None, GlowMode::Add).is_err());
    }
    for gate in [-0.01, 1.01, f32::NAN, f32::INFINITY] {
        assert!(Glow::new(3, 1.0, Some(gate), GlowMode::Screen).is_err());
    }
    assert!(Glow::new(1, 0.0, Some(0.0), GlowMode::Add).is_ok());
    assert!(Glow::new(31, 16.0, Some(1.0), GlowMode::Screen).is_ok());
}

#[test]
fn glow_declares_separable_float_blur_after_an_upstream_copy() {
    let desc = image_desc(17, 13);
    let (graph, input, copied, output) =
        compose_glow(&desc, Glow::new(3, 1.25, Some(0.3), GlowMode::Add).unwrap());
    assert_ne!(copied, input);
    assert_ne!(output, copied);
    let output_desc = graph
        .image_desc(output)
        .expect("Glow must preserve image metadata");
    assert_eq!(output_desc.color, desc.color);
    assert_eq!(output_desc.kind, desc.kind);
    assert_eq!(output_desc.channels, desc.channels);
    assert_eq!(output_desc.texture.format, PixelFormat::Rgba8);
    assert_eq!(output_desc.texture.extent, Extent::new_2d(17, 13));

    let plan = graph.finish().unwrap();
    let descriptor = |id| {
        plan.textures()
            .iter()
            .find(|resource| resource.id == id)
            .unwrap()
            .desc
    };
    assert!(matches!(
        plan.passes().get(1),
        Some(Pass::CopyTexture { source, destination }) if *source == input && *destination == copied
    ));
    let compute_passes: Vec<_> = plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            Pass::Compute(pass) => Some(pass),
            _ => None,
        })
        .collect();
    let [prefilter, horizontal, vertical, composite] = compute_passes.as_slice() else {
        panic!("Glow must declare emission, horizontal and vertical Gaussian blur, and composite");
    };
    assert_eq!(prefilter.reads, [copied]);
    assert_eq!(prefilter.writes.len(), 1);
    for pass in [horizontal, vertical] {
        assert_eq!(pass.reads.len(), 1);
        assert_eq!(pass.writes.len(), 1);
        let mut words = pass
            .parameters
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_ne_bytes);
        assert_eq!(words.next(), Some(17), "Gaussian width");
        assert_eq!(words.next(), Some(13), "Gaussian height");
        assert_eq!(words.next(), Some(3), "Gaussian radius");

        let scratch = descriptor(pass.writes[0]);
        assert_eq!(scratch.extent, desc.texture.extent);
        assert_eq!(scratch.format, PixelFormat::Rgba32Float);
    }
    assert_eq!(
        descriptor(prefilter.writes[0]).format,
        PixelFormat::Rgba32Float
    );
    assert_eq!(
        horizontal.shader.as_str(),
        "motionforge.gaussian.horizontal"
    );
    assert_eq!(vertical.shader.as_str(), "motionforge.gaussian.vertical");
    assert_eq!(horizontal.reads, prefilter.writes);
    assert_eq!(vertical.reads, horizontal.writes);
    assert_eq!(composite.reads.len(), 2);
    assert!(composite.reads.contains(&copied));
    assert!(composite.reads.contains(&vertical.writes[0]));
    assert_eq!(composite.writes, [output]);
    for pass in compute_passes {
        assert_eq!(pass.workgroups, [2, 1, 1], "dispatch for {}", pass.label);
    }
}

#[cfg(feature = "wgpu")]
mod gpu_oracle {
    use super::*;
    use motionforge::prelude::{FrameDesc, Timestamp};
    use motionforge::wgpu::WgpuBackendError;
    use motionforge::{GraphSession, ProcessingSessionError};

    #[derive(Clone, Copy)]
    struct Settings {
        radius: u32,
        intensity: f32,
        gate: Option<f32>,
        screen: bool,
    }

    fn linear(byte: u8) -> f64 {
        let value = f64::from(byte) / 255.0;
        if value <= 0.04045 {
            value / 12.92
        } else {
            ((value + 0.055) / 1.055).powf(2.4)
        }
    }

    fn encoded(linear: f64) -> u8 {
        let clamped = linear.clamp(0.0, 1.0);
        let value = if clamped <= 0.0031308 {
            clamped * 12.92
        } else {
            1.055 * clamped.powf(1.0 / 2.4) - 0.055
        };
        (value * 255.0).round() as u8
    }

    fn reference(input: &[u8], width: u32, height: u32, settings: Settings) -> Vec<u8> {
        let width = width as i32;
        let height = height as i32;
        let radius = settings.radius as i32;
        let sigma = f64::from(settings.radius) / 3.0;
        let index = |x, y| (y * width + x) as usize;
        let emission: Vec<[f64; 3]> = input
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| {
                let rgb = [linear(pixel[0]), linear(pixel[1]), linear(pixel[2])];
                let luminance = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
                let weight = if settings
                    .gate
                    .is_none_or(|gate| luminance >= f64::from(gate))
                {
                    f64::from(pixel[3]) / 255.0
                } else {
                    0.0
                };
                rgb.map(|channel| channel * weight)
            })
            .collect();

        let mut result = input.to_vec();
        for y in 0..height {
            for x in 0..width {
                let offset = 4 * index(x, y);
                if input[offset + 3] == 0 || settings.intensity == 0.0 {
                    continue;
                }
                // Direct two-dimensional evaluation avoids the GPU's separable implementation
                // and does not use the production kernel generator or its rounded coefficients.
                let mut sum = [0.0; 3];
                let mut normalization = 0.0;
                for dy in -radius..=radius {
                    for dx in -radius..=radius {
                        let weight = (-f64::from(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp();
                        let source_x = (x + dx).clamp(0, width - 1);
                        let source_y = (y + dy).clamp(0, height - 1);
                        let source = emission[index(source_x, source_y)];
                        for (sum, source) in sum.iter_mut().zip(source) {
                            *sum += weight * source;
                        }
                        normalization += weight;
                    }
                }
                for (channel, sum) in sum.into_iter().enumerate() {
                    let base = linear(input[offset + channel]);
                    let glow = f64::from(settings.intensity) * sum / normalization;
                    let composite = if settings.screen {
                        1.0 - (1.0 - base) * (1.0 - glow.clamp(0.0, 1.0))
                    } else {
                        base + glow
                    };
                    result[offset + channel] = encoded(composite);
                }
            }
        }
        result
    }

    fn render(width: u32, height: u32, input_pixels: &[u8], settings: Settings) -> Option<Vec<u8>> {
        let desc = image_desc(width, height);
        let mode = if settings.screen {
            GlowMode::Screen
        } else {
            GlowMode::Add
        };
        let config = Glow::new(settings.radius, settings.intensity, settings.gate, mode).unwrap();
        let (graph, input, _, output) = compose_glow(&desc, config);
        let output_texture = graph.texture_desc(output).unwrap();
        let mut session = match GraphSession::new(graph, input, output, 1) {
            Ok(session) => session,
            Err(ProcessingSessionError::Backend(WgpuBackendError::Context(error)))
                if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") =>
            {
                eprintln!("skipping Glow execution: no wgpu context: {error}");
                return None;
            }
            Err(error) => panic!("Glow GraphSession setup failed for {width}×{height}: {error}"),
        };
        let descriptor = FrameDesc {
            image: desc.texture,
            color: desc.color,
            timestamp: Timestamp(0.375),
            index: 9,
        };
        session.submit(descriptor, input_pixels.to_vec()).unwrap();
        loop {
            if let Some(frame) = session.poll_completed().unwrap() {
                assert_eq!(
                    frame.descriptor,
                    FrameDesc {
                        image: output_texture,
                        ..descriptor
                    }
                );
                return Some(frame.pixels);
            }
            std::thread::yield_now();
        }
    }

    fn assert_matches(input: &[u8], actual: &[u8], expected: &[u8], label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label} packed pixel length");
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
                    "{label} pixel {index}, RGB channel {channel}: GPU={}, CPU={}, tolerance={tolerance}",
                    actual[channel],
                    expected[channel],
                );
            }
        }
    }

    #[test]
    fn glow_renders_gated_add_and_ungated_screen_on_partial_workgroups() {
        let (width, height) = (17, 13);
        let mut input = [48, 61, 82, 255].repeat((width * height) as usize);
        let offset = |x, y| (4 * (y * width + x)) as usize;
        for (x, y, rgba) in [
            (0, 0, [244, 206, 172, 255]),
            (8, 6, [255, 231, 190, 128]),
            (10, 6, [90, 90, 90, 255]),
            (16, 12, [251, 240, 255, 0]),
        ] {
            let start = offset(x, y);
            input[start..start + 4].copy_from_slice(&rgba);
        }
        let add = Settings {
            radius: 3,
            intensity: 1.25,
            gate: Some(0.3),
            screen: false,
        };
        let screen = Settings {
            gate: None,
            screen: true,
            ..add
        };
        let Some(add_actual) = render(width, height, &input, add) else {
            return;
        };
        let screen_actual =
            render(width, height, &input, screen).expect("wgpu context already initialized");
        assert_matches(
            &input,
            &add_actual,
            &reference(&input, width, height, add),
            "gated Add",
        );
        assert_matches(
            &input,
            &screen_actual,
            &reference(&input, width, height, screen),
            "ungated Screen",
        );
        assert_ne!(add_actual, screen_actual);
        for (x, y) in [(1, 0), (8, 7)] {
            let red = offset(x, y);
            assert!(add_actual[red] > input[red], "visible halo at ({x}, {y})");
        }
        let far_from_opaque_sources = offset(15, 12);
        assert_eq!(
            &add_actual[far_from_opaque_sources..far_from_opaque_sources + 4],
            &input[far_from_opaque_sources..far_from_opaque_sources + 4],
            "transparent source does not seed gated glow",
        );
    }

    #[test]
    fn glow_clamps_kernel_coordinates_on_one_pixel_and_zero_intensity_is_exact() {
        let input = [147, 194, 83, 161];
        let screen = Settings {
            radius: 5,
            intensity: 0.75,
            gate: None,
            screen: true,
        };
        let Some(actual) = render(1, 1, &input, screen) else {
            return;
        };
        assert_matches(
            &input,
            &actual,
            &reference(&input, 1, 1, screen),
            "1×1 Screen",
        );
        assert_ne!(actual, input);
        let identity = Settings {
            intensity: 0.0,
            ..screen
        };
        assert_eq!(
            render(1, 1, &input, identity).expect("wgpu context already initialized"),
            input,
            "zero intensity must preserve every RGBA byte",
        );
    }
}
