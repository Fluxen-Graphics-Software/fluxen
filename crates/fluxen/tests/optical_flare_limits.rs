use fluxen::advanced::EffectError;
use fluxen::algorithms::{
    FlareColor, FlareElement, FlareSource, LensFlare, MAX_GPU_FLARE_ELEMENTS, lens_flare_rgba8,
};
use fluxen::graph::{OpticalFlareNode, RenderGraph};
use fluxen::{TextureDesc, TextureUsage};

fn flare_with_elements(count: usize) -> LensFlare {
    LensFlare::new(
        FlareSource::new(0.5, 0.5).unwrap(),
        (0..count)
            .map(|_| FlareElement::Glow {
                radius: 0.2,
                intensity: 0.1,
                color: FlareColor::WARM_WHITE,
            })
            .collect(),
    )
    .unwrap()
}

#[test]
fn gpu_graph_rejects_more_than_eight_flare_elements_without_mutating_graph() {
    let flare = flare_with_elements(9);
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            17,
            9,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();

    let result = graph.attach(OpticalFlareNode::new(input, flare));
    assert!(
        result.is_err(),
        "GPU lowering must not silently ignore flare elements after the eighth"
    );
    assert!(matches!(
        result,
        Err(EffectError::TooManyFlareElements {
            actual: 9,
            maximum: MAX_GPU_FLARE_ELEMENTS
        })
    ));

    let plan = graph.finish().unwrap();
    assert!(plan.passes().is_empty(), "rejected attachment added a pass");
    assert_eq!(
        plan.textures().len(),
        1,
        "rejected attachment added a texture"
    );
}

#[test]
fn cpu_flare_reference_keeps_support_for_more_than_eight_elements() {
    let input = vec![0; 17 * 9 * 4];
    let eight = flare_with_elements(8);
    let nine = flare_with_elements(9);

    let eight_output = lens_flare_rgba8(&input, 17, 9, &eight).unwrap();
    let nine_output = lens_flare_rgba8(&input, 17, 9, &nine).unwrap();
    let center_red = (4 * 17 + 8) * 4;

    assert_eq!(eight.elements().len(), 8);
    assert_eq!(nine.elements().len(), 9);
    assert!(
        nine_output[center_red] > eight_output[center_red],
        "CPU rendering must include the ninth configured element"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn static_single_glow_matches_the_general_gpu_kernel_in_all_output_formats() {
    use std::time::{Duration, Instant};

    use fluxen::algorithms::FlareOutput;
    use fluxen::graph::{GraphOutputs, OutputBinding, OutputResource};
    use fluxen::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use fluxen::{GraphOutputValue, GraphSession, ProcessingSessionError};

    const WIDTH: u32 = 17;
    const HEIGHT: u32 = 19;
    let flare = LensFlare::new(
        FlareSource::new(0.5, 0.5).unwrap(),
        vec![FlareElement::Glow {
            radius: 0.24,
            intensity: 2.0,
            color: FlareColor::WARM_WHITE,
        }],
    )
    .unwrap();
    let descriptor = TextureDesc::rgba8_2d(
        WIDTH,
        HEIGHT,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let formats = [
        FlareOutput::Rgba8,
        FlareOutput::Rgba16Float,
        FlareOutput::Rgba32Float,
    ];
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    graph
        .add_upload(input, vec![0; (WIDTH * HEIGHT * 4) as usize])
        .unwrap();
    let mut bindings = Vec::new();
    for format in formats {
        let flare = flare.clone().with_output(format);
        let specialized = graph
            .attach(OpticalFlareNode::new(input, flare.clone()))
            .unwrap();
        let general = graph
            .attach(OpticalFlareNode::with_animatable_source(input, flare))
            .unwrap();
        bindings.push(OutputBinding::new(
            format!("{format:?}-static"),
            OutputResource::Texture(specialized),
        ));
        bindings.push(OutputBinding::new(
            format!("{format:?}-general"),
            OutputResource::Texture(general),
        ));
    }
    let outputs = GraphOutputs::try_new(bindings).unwrap();
    let gpu_required = std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1");
    let mut session = match GraphSession::new_outputs(graph, input, outputs, 1) {
        Ok(session) => session,
        Err(ProcessingSessionError::Backend(
            error @ fluxen::wgpu::WgpuBackendError::Context(_),
        )) if !gpu_required => {
            eprintln!("SKIP static Glow GPU equivalence: {error}");
            return;
        }
        Err(error) => panic!("static Glow GPU session setup failed: {error}"),
    };

    let mut pixels = (0..(WIDTH * HEIGHT))
        .flat_map(|index| {
            [
                (index * 7 % 251) as u8,
                (index * 13 % 253) as u8,
                (index * 19 % 255) as u8,
                [0, 37, 127, 255][index as usize % 4],
            ]
        })
        .collect::<Vec<_>>();
    let center = ((HEIGHT / 2) * WIDTH + WIDTH / 2) as usize;
    pixels[center * 4] = 0;
    pixels[center * 4 + 3] = 255;
    let expected = lens_flare_rgba8(&pixels, WIDTH, HEIGHT, &flare).unwrap();
    session
        .submit_outputs(
            FrameDesc {
                image: descriptor,
                color: ColorMetadata {
                    color_space: ColorSpace::Linear,
                    alpha_mode: AlphaMode::Straight,
                },
                timestamp: Timestamp(0.0),
                index: 0,
            },
            pixels,
        )
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        assert!(
            Instant::now() < deadline,
            "static Glow GPU readback timed out"
        );
        std::thread::yield_now();
    };
    assert_eq!(batch.outputs.len(), formats.len() * 2);
    for (format, pair) in formats.into_iter().zip(batch.outputs.as_chunks::<2>().0) {
        assert_eq!(pair[0].name, format!("{format:?}-static"));
        assert_eq!(pair[1].name, format!("{format:?}-general"));
        let [
            GraphOutputValue::Texture {
                descriptor: static_descriptor,
                pixels: specialized,
            },
            GraphOutputValue::Texture {
                descriptor: general_descriptor,
                pixels: general,
            },
        ] = [&pair[0].value, &pair[1].value]
        else {
            panic!("{format:?} must return two packed textures");
        };
        assert_eq!(static_descriptor, general_descriptor);
        assert_eq!(static_descriptor.extent, descriptor.extent);
        assert_eq!(static_descriptor.format, format.pixel_format());
        assert_eq!(
            specialized.len(),
            (WIDTH * HEIGHT) as usize * format.pixel_format().bytes_per_texel()
        );
        assert!(
            specialized == general,
            "{format:?} differs from ordinary Lens Flare"
        );
        match format {
            FlareOutput::Rgba8 => {
                for (index, (actual, reference)) in specialized
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(expected.as_chunks::<4>().0)
                    .enumerate()
                {
                    assert_eq!(actual[3], reference[3], "alpha at pixel {index}");
                    assert!(
                        actual[..3]
                            .iter()
                            .zip(reference)
                            .all(|(actual, reference)| actual.abs_diff(*reference) <= 2),
                        "RGB at pixel {index} differs from CPU reference: {actual:?} vs {reference:?}"
                    );
                }
                assert_eq!(specialized[center * 4], 255);
            }
            FlareOutput::Rgba16Float => {
                let red =
                    u16::from_ne_bytes(specialized[center * 8..center * 8 + 2].try_into().unwrap());
                assert_eq!(red, 0x4000, "half-float red must retain 2.0");
            }
            FlareOutput::Rgba32Float => {
                let red = f32::from_ne_bytes(
                    specialized[center * 16..center * 16 + 4]
                        .try_into()
                        .unwrap(),
                );
                assert_eq!(red, 2.0, "single-precision red must retain 2.0");
            }
        }
    }
}
