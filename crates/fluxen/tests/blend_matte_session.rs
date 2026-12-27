#![cfg(feature = "wgpu")]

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
    let mut session = match fixture.session(false) {
        Ok(session) => session,
        Err(ProcessingSessionError::Backend(
            error @ fluxen::wgpu::WgpuBackendError::Context(_),
        )) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") => {
            eprintln!("SKIP: no runtime adapter for the dynamic gray matte: {error}");
            return;
        }
        Err(error) => panic!("shuffled matte must satisfy named session preflight: {error}"),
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
