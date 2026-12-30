#![cfg(feature = "wgpu")]

mod support;

use fluxen::{
    GraphOutputValue, GraphSession, ProcessingSessionError,
    algorithms::{Blend, BlendMode, ChannelShuffle, RgbaChannel, ShuffleSource},
    graph::{
        BlendMaskFit, BlendNode, GraphInputs, GraphOutputs, GraphSessionInput, InputBinding,
        InputResource, OutputBinding, OutputResource, Pass, RenderGraph, ShuffleNode, TextureId,
    },
    prelude::{
        AlphaMode, ColorMetadata, ColorSpace, FrameDesc, TextureDesc, TextureUsage, Timestamp,
    },
};

const WIDTH: u32 = 17;
const HEIGHT: u32 = 13;

fn texture(width: u32, height: u32) -> TextureDesc {
    TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    )
}

struct MatteGraph {
    graph: RenderGraph,
    primary: TextureId,
    foreground: TextureId,
    source_matte: TextureId,
    prepared_matte: TextureId,
    output: TextureId,
}

impl MatteGraph {
    fn new(connected_matte: bool) -> Self {
        let mut graph = RenderGraph::new();
        let primary = graph.import_texture(texture(WIDTH, HEIGHT)).unwrap();
        let foreground = graph.import_texture(texture(WIDTH, HEIGHT)).unwrap();
        let source_matte = graph.import_texture(texture(2, 1)).unwrap();
        let prepared_matte = graph
            .attach(ShuffleNode::new(
                source_matte,
                ChannelShuffle::identity().with_alpha(ShuffleSource::Primary(RgbaChannel::Red)),
            ))
            .expect("move gray input to matte alpha without rescaling");
        let blend = BlendNode::new(
            primary,
            foreground,
            Blend::new(BlendMode::Normal, 1.0).unwrap(),
        );
        let blend = if connected_matte {
            blend
                .with_mask(prepared_matte)
                .with_mask_fit(BlendMaskFit::Contain)
        } else {
            blend
        };
        let output = graph.attach(blend).unwrap();
        Self {
            graph,
            primary,
            foreground,
            source_matte,
            prepared_matte,
            output,
        }
    }

    fn session(
        self,
        map_unrelated_small_output: bool,
    ) -> Result<GraphSession, ProcessingSessionError> {
        let inputs = GraphInputs::try_new(vec![
            InputBinding::new("base", InputResource::Texture(self.primary)),
            InputBinding::new("foreground", InputResource::Texture(self.foreground)),
            InputBinding::new("matte", InputResource::Texture(self.source_matte)),
        ])
        .unwrap();
        let mut outputs = vec![OutputBinding::new(
            "blend",
            OutputResource::Texture(self.output),
        )];
        if map_unrelated_small_output {
            outputs.push(OutputBinding::new(
                "unrelated",
                OutputResource::Texture(self.prepared_matte),
            ));
        }
        GraphSession::new_with_inputs(
            self.graph,
            inputs,
            "base",
            GraphOutputs::try_new(outputs).unwrap(),
            1,
        )
    }
}

#[test]
fn differently_sized_dynamic_matte_can_be_shuffled_before_blend() {
    let graph_contract = MatteGraph::new(true);
    assert_eq!(
        graph_contract
            .graph
            .texture_desc(graph_contract.prepared_matte)
            .unwrap()
            .extent,
        texture(2, 1).extent,
    );
    let plan = graph_contract.graph.finish().unwrap();
    let [Pass::Compute(shuffle), Pass::Compute(blend)] = plan.passes() else {
        panic!("expected one source-sized Shuffle followed by a Blend");
    };
    assert_eq!(shuffle.shader.as_str(), "motionforge.shuffle.single");
    assert_eq!(shuffle.reads, [graph_contract.source_matte]);
    assert_eq!(shuffle.writes, [graph_contract.prepared_matte]);
    assert_eq!(shuffle.workgroups, [1, 1, 1]);
    assert_eq!(
        shuffle.parameters,
        [0_u32, 1, 2, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>()
    );
    assert_eq!(blend.shader.as_str(), "motionforge.blend");
    assert_eq!(
        blend.reads,
        [
            graph_contract.primary,
            graph_contract.foreground,
            graph_contract.prepared_matte
        ]
    );
    assert_eq!(blend.writes, [graph_contract.output]);
    assert_eq!(blend.workgroups, [2, 1, 1]);

    let fixture = MatteGraph::new(true);
    let output_id = fixture.output;
    let Some(mut session) = support::session_or_skip(fixture.session(false)) else {
        return;
    };
    let descriptor = FrameDesc {
        image: texture(WIDTH, HEIGHT),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(3.0 / 24.0),
        index: 3,
    };
    let base = [0, 0, 0, 255].repeat((WIDTH * HEIGHT) as usize);
    let foreground = [255, 255, 255, 255].repeat((WIDTH * HEIGHT) as usize);
    let source_matte = [0, 77, 44, 255, 255, 77, 44, 255];
    session
        .submit_inputs(
            descriptor,
            &[
                GraphSessionInput {
                    name: "base",
                    pixels: &base,
                },
                GraphSessionInput {
                    name: "foreground",
                    pixels: &foreground,
                },
                GraphSessionInput {
                    name: "matte",
                    pixels: &source_matte,
                },
            ],
        )
        .unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    assert_eq!(batch.descriptor.index, descriptor.index);
    assert_eq!(batch.descriptor.timestamp, descriptor.timestamp);
    assert_eq!(batch.descriptor.color, descriptor.color);
    let [output] = batch.outputs.as_slice() else {
        panic!("expected one selected Blend output");
    };
    assert_eq!(output.name, "blend");
    assert_eq!(output.resource, OutputResource::Texture(output_id));
    let GraphOutputValue::Texture {
        descriptor: result_desc,
        pixels,
    } = &output.value
    else {
        panic!("expected packed RGBA8 Blend output");
    };
    assert_eq!(result_desc.extent, descriptor.image.extent);
    assert_eq!(pixels.len(), (WIDTH * HEIGHT * 4) as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let alpha = if (2..=10).contains(&y) {
                ((f64::from(x) + 0.5) / 8.5 - 0.5).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let expected = (255.0 * alpha).round() as u8;
            let offset = ((y * WIDTH + x) * 4) as usize;
            assert_eq!(pixels[offset + 3], 255, "opaque pixel ({x},{y})");
            for &actual in &pixels[offset..offset + 3] {
                assert!(
                    actual.abs_diff(expected) <= 1,
                    "pixel ({x},{y}): expected {expected}, got {actual}"
                );
            }
        }
    }
}

#[test]
fn differently_sized_shuffle_without_blend_matte_binding_is_still_rejected() {
    let result = MatteGraph::new(false).session(true);
    let Err(ProcessingSessionError::InputDescriptorMismatch { expected, actual }) = result else {
        panic!("an unrelated small shuffle must not acquire matte extent privileges");
    };
    assert_eq!(expected.extent, texture(WIDTH, HEIGHT).extent);
    assert_eq!(actual.extent, texture(2, 1).extent);
}

fn affine_input_graph(
    canvas: TextureDesc,
    raw: TextureDesc,
    primary: &str,
    connected: bool,
) -> (
    Result<GraphSession, ProcessingSessionError>,
    fluxen::graph::GraphParameterSnapshot,
) {
    use fluxen::algorithms::{AffineWarp, Exposure};
    use fluxen::graph::{
        AffineWarpNode, ExposureNode, GraphParameterSnapshot, GraphParameterUpdate,
        GraphParameterValue,
    };
    let mut graph = RenderGraph::new();
    let base = graph.import_texture(canvas).unwrap();
    let source = graph.import_texture(raw).unwrap();
    let shuffled = graph
        .attach(ShuffleNode::new(source, ChannelShuffle::identity()))
        .unwrap();
    let exposed = graph
        .attach(ExposureNode::with_animatable_stops(
            shuffled,
            Exposure::new(0.0).unwrap(),
        ))
        .unwrap();
    let normalized = graph
        .attach(
            AffineWarpNode::new(exposed, AffineWarp::new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]))
                .with_output_extent(canvas.extent),
        )
        .unwrap();
    let parameter = graph
        .parameters_for_output(normalized)
        .into_iter()
        .find(|slot| slot.name == "exposure.stops")
        .unwrap()
        .id;
    let snapshot = GraphParameterSnapshot::try_new(vec![GraphParameterUpdate::new(
        parameter,
        GraphParameterValue::F32(1.0),
    )])
    .unwrap();
    let blend = graph
        .attach(BlendNode::new(
            base,
            if connected { normalized } else { base },
            Blend::new(BlendMode::Normal, 1.0).unwrap(),
        ))
        .unwrap();
    let inputs = GraphInputs::try_new(vec![
        InputBinding::new("canvas", InputResource::Texture(base)),
        InputBinding::new("raw", InputResource::Texture(source)),
    ])
    .unwrap();
    let mut selected = vec![OutputBinding::new("blend", OutputResource::Texture(blend))];
    if !connected {
        selected.push(OutputBinding::new(
            "isolated",
            OutputResource::Texture(normalized),
        ));
    }
    let session = GraphSession::new_with_inputs(
        graph,
        inputs,
        primary,
        GraphOutputs::try_new(selected).unwrap(),
        1,
    );
    (session, snapshot)
}

#[test]
fn affine_input_must_feed_a_blend_color_branch() {
    let (result, _) = affine_input_graph(texture(5, 3), texture(3, 2), "canvas", false);
    assert!(
        matches!(result, Err(ProcessingSessionError::InputDescriptorMismatch { expected, actual })
        if expected == texture(5, 3) && actual == texture(3, 2))
    );
}

#[test]
fn affine_input_preserves_named_geometry_for_either_primary() {
    for (width, height, raw_width, raw_height, primary) in [
        (5, 3, 3, 2, "canvas"),
        (5, 3, 3, 2, "raw"),
        (17, 3, 9, 7, "canvas"),
    ] {
        let canvas = texture(width, height);
        let raw = texture(raw_width, raw_height);
        let (result, snapshot) = affine_input_graph(canvas, raw, primary, true);
        let Some(mut session) = support::session_or_skip(result) else {
            return;
        };
        let base = [16, 36, 180, 255].repeat((width * height) as usize);
        let source: Vec<u8> = (0..raw_width * raw_height)
            .flat_map(|i| [40 + i as u8, 24 + (i / raw_width) as u8 * 8, 12, 255])
            .collect();
        let descriptor = FrameDesc {
            image: if primary == "raw" { raw } else { canvas },
            color: ColorMetadata {
                color_space: ColorSpace::Linear,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.25),
            index: 6,
        };
        let inputs = [
            GraphSessionInput {
                name: "canvas",
                pixels: &base,
            },
            GraphSessionInput {
                name: "raw",
                pixels: &source,
            },
        ];
        let short = [
            GraphSessionInput {
                name: "canvas",
                pixels: &base,
            },
            GraphSessionInput {
                name: "raw",
                pixels: &source[..source.len() - 4],
            },
        ];
        assert!(session.submit_inputs(descriptor, &short).is_err());
        assert_eq!(session.pending_len(), 0);
        for (gain, parameters) in [(1, None), (2, Some(snapshot))] {
            if let Some(parameters) = parameters {
                session
                    .submit_inputs_with_parameters(descriptor, &inputs, parameters)
                    .unwrap();
            } else {
                session.submit_inputs(descriptor, &inputs).unwrap();
            }
            let batch = loop {
                if let Some(batch) = session.poll_outputs_completed().unwrap() {
                    break batch;
                }
                std::thread::yield_now();
            };
            assert_eq!(batch.descriptor, descriptor);
            assert_eq!(batch.outputs.len(), 1);
            let GraphOutputValue::Texture {
                descriptor: result,
                pixels,
            } = &batch.outputs[0].value
            else {
                panic!("expected Blend texture");
            };
            assert_eq!(result.extent, canvas.extent);
            assert_eq!(pixels.len(), base.len());
            for y in 0..height {
                for x in 0..width {
                    let offset = ((y * width + x) * 4) as usize;
                    let mut expected = [16, 36, 180, 255];
                    if x < raw_width && y < raw_height {
                        let start = ((y * raw_width + x) * 4) as usize;
                        for c in 0..3 {
                            expected[c] = source[start + c] * gain;
                        }
                    }
                    assert_eq!(
                        &pixels[offset..offset + 4],
                        &expected,
                        "{primary} gain {gain} output ({x}, {y})"
                    );
                }
            }
        }
    }
}

fn stacked_input_session(
    primary: &str,
    warp_mask: bool,
    connected: bool,
) -> Result<GraphSession, ProcessingSessionError> {
    use fluxen::{algorithms::AffineWarp, graph::AffineWarpNode};

    let mut graph = RenderGraph::new();
    let canvas = texture(5, 3);
    let background = graph.import_texture(canvas).unwrap();
    let layer = graph.import_texture(texture(3, 2)).unwrap();
    let top = graph.import_texture(texture(1, 1)).unwrap();
    let mask = graph
        .import_texture(if warp_mask { texture(2, 1) } else { canvas })
        .unwrap();
    let inputs = GraphInputs::try_new(
        [
            ("base", background),
            ("layer", layer),
            ("top", top),
            ("mask", mask),
        ]
        .map(|(name, id)| InputBinding::new(name, InputResource::Texture(id)))
        .into(),
    )
    .unwrap();
    let warp = |id| {
        AffineWarpNode::new(id, AffineWarp::new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]))
            .with_output_extent(canvas.extent)
    };
    let layer = graph.attach(warp(layer)).unwrap();
    let top = graph.attach(warp(top)).unwrap();
    let mask = if warp_mask {
        let alpha = ChannelShuffle::identity().with_alpha(ShuffleSource::Primary(RgbaChannel::Red));
        let shuffled = graph.attach(ShuffleNode::new(mask, alpha)).unwrap();
        let warped = graph.attach(warp(shuffled)).unwrap();
        let shader = fluxen::effects::ShaderEffect::new(
            "fluxen.test.matte",
            r#"
            @group(0) @binding(0) var src: texture_2d<f32>;
            @group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;
            @group(0) @binding(2) var<uniform> params: vec4<f32>;
            @compute @workgroup_size(8, 8)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if any(id.xy >= textureDimensions(src)) { return; }
                let p = vec2<i32>(id.xy);
                textureStore(dst, p, vec4<f32>(params.rgb, textureLoad(src, p, 0).a));
            }
            "#,
        )
        .with_parameters(vec![0; 16])
        .with_workgroup_size([8, 8, 1]);
        graph
            .attach(fluxen::graph::ShaderNode::new(warped, shader))
            .unwrap()
    } else {
        mask
    };
    let normal = Blend::new(BlendMode::Normal, 1.0).unwrap();
    let lower = graph
        .attach(BlendNode::new(background, layer, normal).with_mask(mask))
        .unwrap();
    let stack = graph
        .attach(BlendNode::new(
            if connected { lower } else { background },
            top,
            normal,
        ))
        .unwrap();
    let mut outputs = vec![OutputBinding::new("stack", OutputResource::Texture(stack))];
    if !connected {
        outputs.push(OutputBinding::new("lower", OutputResource::Texture(lower)));
    }
    GraphSession::new_with_inputs(
        graph,
        inputs,
        primary,
        GraphOutputs::try_new(outputs).unwrap(),
        1,
    )
}

#[test]
fn stacked_input_rejects_an_independently_selected_blend() {
    assert!(matches!(stacked_input_session("layer", false, false),
            Err(ProcessingSessionError::InputDescriptorMismatch { expected, actual })
            if expected == texture(3, 2) && actual == texture(1, 1)));
}

#[test]
fn stacked_input_respects_each_source_and_matte_extent() {
    let blue = [0, 0, 255, 255];
    let red = [255, 0, 0, 255];
    let green = [0, 255, 0, 255];
    let base = blue.repeat(15);
    let layer = red.repeat(6);
    let mut direct = [0, 0, 0, 0].repeat(15);
    direct[7] = 255;
    direct[31] = 255;
    let gray = [0, 0, 0, 255, 255, 0, 0, 0];
    for (primary, image) in [("layer", texture(3, 2)), ("top", texture(1, 1))] {
        for warp_mask in [false, true] {
            let Some(mut session) =
                support::session_or_skip(stacked_input_session(primary, warp_mask, true))
            else {
                return;
            };
            let descriptor = FrameDesc {
                image,
                color: ColorMetadata {
                    color_space: ColorSpace::Linear,
                    alpha_mode: AlphaMode::Opaque,
                },
                timestamp: Timestamp(0.5),
                index: 9,
            };
            let mask = if warp_mask { &gray[..] } else { &direct };
            let mut inputs = [
                GraphSessionInput {
                    name: "base",
                    pixels: &base,
                },
                GraphSessionInput {
                    name: "layer",
                    pixels: &layer,
                },
                GraphSessionInput {
                    name: "top",
                    pixels: &green,
                },
                GraphSessionInput {
                    name: "mask",
                    pixels: &mask[4..],
                },
            ];
            assert!(session.submit_inputs(descriptor, &inputs).is_err());
            assert_eq!(session.pending_len(), 0);
            inputs[3].pixels = mask;
            session.submit_inputs(descriptor, &inputs).unwrap();
            let batch = loop {
                if let Some(batch) = session.poll_outputs_completed().unwrap() {
                    break batch;
                }
                std::thread::yield_now();
            };
            assert_eq!(batch.descriptor, descriptor);
            assert_eq!(batch.outputs.len(), 1);
            assert_eq!(batch.outputs[0].name, "stack");
            let GraphOutputValue::Texture {
                descriptor: result,
                pixels,
            } = &batch.outputs[0].value
            else {
                panic!("expected the stacked texture");
            };
            assert_eq!(result.extent, texture(5, 3).extent);
            let mut expected = [blue; 15];
            expected[0] = green;
            expected[1] = red;
            if !warp_mask {
                expected[7] = red;
            }
            assert_eq!(
                pixels.as_slice(),
                expected.as_flattened(),
                "{primary}, warped mask {warp_mask}"
            );
        }
    }
}

fn nested_matte_session(
    primary: &str,
    shuffle: bool,
) -> Result<GraphSession, ProcessingSessionError> {
    use fluxen::{algorithms::AffineWarp, graph::AffineWarpNode};

    let mut graph = RenderGraph::new();
    let base = graph.import_texture(texture(5, 1)).unwrap();
    let paint = graph.import_texture(texture(5, 1)).unwrap();
    let stencil = graph.import_texture(texture(3, 1)).unwrap();
    let point = graph.import_texture(texture(1, 1)).unwrap();
    let inputs = GraphInputs::try_new(vec![
        InputBinding::new("base", InputResource::Texture(base)),
        InputBinding::new("paint", InputResource::Texture(paint)),
        InputBinding::new("stencil", InputResource::Texture(stencil)),
        InputBinding::new("point", InputResource::Texture(point)),
    ])
    .unwrap();
    let expanded = graph
        .attach(
            AffineWarpNode::new(point, AffineWarp::new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]))
                .with_output_extent(texture(3, 1).extent),
        )
        .unwrap();
    let normal = Blend::new(BlendMode::Normal, 1.0).unwrap();
    let mask = graph
        .attach(BlendNode::new(stencil, expanded, normal))
        .unwrap();
    let mask = if shuffle {
        graph
            .attach(ShuffleNode::new(
                mask,
                ChannelShuffle::identity().with_alpha(ShuffleSource::Primary(RgbaChannel::Red)),
            ))
            .unwrap()
    } else {
        mask
    };
    let output = graph
        .attach(BlendNode::new(base, paint, normal).with_mask(mask))
        .unwrap();
    GraphSession::new_with_inputs(
        graph,
        inputs,
        primary,
        GraphOutputs::try_new(vec![OutputBinding::new(
            "painted",
            OutputResource::Texture(output),
        )])
        .unwrap(),
        1,
    )
}

#[test]
fn nested_matte_cannot_admit_outer_colors_through_the_matte_alone() {
    assert!(matches!(nested_matte_session("point", false),
        Err(ProcessingSessionError::InputDescriptorMismatch { expected, actual })
        if expected == texture(1, 1) && actual == texture(5, 1)));
}

#[test]
fn nested_matte_composes_sources_before_sampling_its_alpha() {
    let blue = [0, 0, 255, 255];
    let gold = [255, 192, 0, 255];
    let base = blue.repeat(5);
    let paint = gold.repeat(5);
    let stencil = [0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 255];
    let point = [255, 0, 0, 255];
    for shuffle in [false, true] {
        let Some(mut session) = support::session_or_skip(nested_matte_session("base", shuffle))
        else {
            return;
        };
        let descriptor = FrameDesc {
            image: texture(5, 1),
            color: ColorMetadata {
                color_space: ColorSpace::Linear,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.75),
            index: 12,
        };
        let inputs = [
            GraphSessionInput {
                name: "base",
                pixels: &base,
            },
            GraphSessionInput {
                name: "paint",
                pixels: &paint,
            },
            GraphSessionInput {
                name: "stencil",
                pixels: &stencil,
            },
            GraphSessionInput {
                name: "point",
                pixels: &point,
            },
        ];
        session.submit_inputs(descriptor, &inputs).unwrap();
        let batch = loop {
            if let Some(batch) = session.poll_outputs_completed().unwrap() {
                break batch;
            }
            std::thread::yield_now();
        };
        assert_eq!(batch.descriptor, descriptor);
        assert_eq!(batch.outputs.len(), 1);
        assert_eq!(batch.outputs[0].name, "painted");
        let GraphOutputValue::Texture {
            descriptor: result,
            pixels,
        } = &batch.outputs[0].value
        else {
            panic!("expected masked texture");
        };
        assert_eq!(result.extent, descriptor.image.extent);
        let expected = [blue, gold, blue, if shuffle { blue } else { gold }, blue];
        assert_eq!(
            pixels.as_slice(),
            expected.as_flattened(),
            "red as alpha {shuffle}"
        );
    }
}
