#![cfg(feature = "wgpu")]

mod support;
use support::session_or_skip;

use fluxen::{
    GraphOutputValue,
    algorithms::{ChannelShuffle, RgbaChannel, ShuffleSource},
    color::{BrightnessContrast, Exposure, Gamma},
    graph::{
        BrightnessContrastNode, ExposureNode, GammaNode, GraphOutputs, GraphParameterSnapshot,
        GraphParameterUpdate, GraphParameterValue, GraphSession, OutputBinding, OutputResource,
        Pass, RenderGraph, ShuffleNode, TextureId,
    },
    prelude::{
        AlphaMode, ColorMetadata, ColorSpace, FrameDesc, TextureDesc, TextureUsage, Timestamp,
    },
};

fn frame(width: u32, height: u32, index: u64) -> FrameDesc {
    FrameDesc {
        image: TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
        index,
        timestamp: Timestamp(index as f64 / 25.0),
    }
}

fn source(descriptor: FrameDesc, pixels: &[u8]) -> (RenderGraph, TextureId) {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor.image).unwrap();
    graph.add_upload(input, pixels.to_vec()).unwrap();
    (graph, input)
}

#[test]
fn registered_rgb_matrix_preserves_alpha_even_with_an_unused_zero_fourth_row() {
    use fluxen::graph::{ComputePass, PointwiseOperation, PointwiseSemantics, ShaderId};
    let descriptor = frame(17, 1, 0);
    let input_pixel = [32, 96, 184, 71];
    let pixels = input_pixel.repeat(17);
    let (mut graph, input) = source(descriptor, &pixels);
    let middle = graph
        .create_texture(TextureDesc::rgba8_2d(
            17,
            1,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap();
    let shader = ShaderId::new("example.rgb-matrix");
    graph
        .register_pointwise_wgsl(
            shader.clone(),
            r#"
        @group(0) @binding(0) var src: texture_2d<f32>;
        @group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;
        @group(0) @binding(2) var<uniform> rows: array<vec4<f32>, 4>;
        @compute @workgroup_size(16, 16, 1)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            if (any(id.xy >= textureDimensions(src))) { return; }
            let pixel = textureLoad(src, vec2<i32>(id.xy), 0);
            let rgb = vec3<f32>(dot(rows[0], pixel), dot(rows[1], pixel), dot(rows[2], pixel));
            textureStore(dst, vec2<i32>(id.xy), vec4<f32>(rgb, pixel.a));
        }
    "#,
            PointwiseSemantics::for_operation(PointwiseOperation::ColorMatrix),
        )
        .unwrap();
    let matrix = [
        [0.0_f32, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ];
    graph
        .add_compute_pass(ComputePass {
            label: "swap R and B".into(),
            shader,
            reads: vec![input],
            writes: vec![middle],
            workgroups: [2, 1, 1],
            parameters: matrix
                .into_iter()
                .flatten()
                .flat_map(f32::to_le_bytes)
                .collect(),
        })
        .unwrap();
    let output = graph
        .attach(GammaNode::new(middle, Gamma::default()))
        .unwrap();
    let Some(mut session) = session_or_skip(GraphSession::new(graph, input, output, 1)) else {
        return;
    };
    let result = session.process(descriptor, pixels).unwrap();
    assert_eq!(result.pixels, [184, 96, 32, 71].repeat(17));
}

#[test]
fn zero_contrast_followed_by_identity_gamma_produces_gray() {
    let descriptor = frame(1, 1, 0);
    let pixels = vec![40, 80, 120, 171];
    let (mut graph, input) = source(descriptor, &pixels);
    let gray = graph
        .attach(BrightnessContrastNode::new(
            input,
            BrightnessContrast::new(0.0, 0.0).unwrap(),
        ))
        .unwrap();
    let output = graph
        .attach(GammaNode::new(gray, Gamma::new(1.0).unwrap()))
        .unwrap();
    let Some(mut session) = session_or_skip(GraphSession::new(graph, input, output, 1)) else {
        return;
    };
    let actual = session.process(descriptor, pixels).unwrap();
    // The neutral midpoint 0.5 lies exactly between UNORM8 levels 127 and 128.
    assert!(
        matches!(
            actual.pixels.as_slice(),
            [127, 127, 127, 171] | [128, 128, 128, 171]
        ),
        "zero contrast must preserve only alpha, got {:?}",
        actual.pixels
    );
}

#[test]
fn repeated_exposure_snapshots_preserve_intermediate_clipping_and_quantization() {
    let pixels = [200, 81, 51, 77];
    let (mut graph, input) = source(frame(1, 1, 0), &pixels);
    let exposure = |input| ExposureNode::with_animatable_stops(input, Exposure::new(0.0).unwrap());
    let first = graph.attach(exposure(input)).unwrap();
    let gamma = graph
        .attach(GammaNode::new(first, Gamma::new(1.0).unwrap()))
        .unwrap();
    let output = graph.attach(exposure(gamma)).unwrap();
    let slots = graph.parameters_for_output(output);
    assert_eq!(slots.len(), 2);
    let snapshot = |first, second| {
        GraphParameterSnapshot::try_new(vec![
            GraphParameterUpdate::new(slots[0].id, GraphParameterValue::F32(first)),
            GraphParameterUpdate::new(slots[1].id, GraphParameterValue::F32(second)),
        ])
        .unwrap()
    };
    let clip = snapshot(1.0, -1.0);
    let quantize = snapshot(-2.0, 2.0);
    let result_frame = {
        let image = graph.texture_desc(output).unwrap();
        move |index| FrameDesc {
            image,
            ..frame(1, 1, index)
        }
    };
    let Some(mut session) = session_or_skip(GraphSession::new(graph, input, output, 2)) else {
        return;
    };
    for (index, parameters) in [(0, clip.clone()), (1, quantize)] {
        session
            .submit_with_parameters(frame(1, 1, index), pixels.to_vec(), parameters)
            .unwrap();
    }
    let results = session.finish().unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].descriptor, result_frame(0));
    // 200 * 2 saturates to 255 before halving, leaving just the red channel at a tie.
    assert!(
        matches!(results[0].pixels.as_slice(), [127 | 128, 81, 51, 77]),
        "clipped readback {:?}",
        results[0].pixels
    );
    assert_eq!(results[1].descriptor, result_frame(1));
    // The non-clipping control stores [50, 20, 13] before scaling back up.
    assert_eq!(results[1].pixels, [200, 80, 52, 77]);
    session
        .submit_with_parameters(frame(1, 1, 2), pixels.to_vec(), clip)
        .unwrap();
    let repeated = session.finish().unwrap();
    assert_eq!(repeated.len(), 1);
    assert_eq!(repeated[0].descriptor, result_frame(2));
    assert_eq!(repeated[0].pixels, results[0].pixels);
}

#[test]
fn selecting_the_intermediate_and_switching_back_preserves_each_rgba8_store() {
    let (mut graph, input) = source(frame(1, 1, 0), &[0; 4]);
    let first = graph
        .attach(ExposureNode::new(input, Exposure::new(-2.0).unwrap()))
        .unwrap();
    let last = graph
        .attach(GammaNode::new(first, Gamma::new(2.0).unwrap()))
        .unwrap();
    let exposed = OutputBinding::new("exposed", OutputResource::Texture(first));
    let corrected = OutputBinding::new("corrected", OutputResource::Texture(last));
    let single = GraphOutputs::try_new(vec![corrected.clone()]).unwrap();
    let both = GraphOutputs::try_new(vec![exposed, corrected]).unwrap();
    let first_desc = graph.texture_desc(first).unwrap();
    let last_desc = graph.texture_desc(last).unwrap();
    let Some(mut session) = session_or_skip(GraphSession::new_with_selectable_outputs(
        graph,
        input,
        single.clone(),
        1,
    )) else {
        return;
    };

    // Quarter brightness stores 3, 8, 36 as 1, 2, 9. Gamma 2 maps those to 16, 23, 48.
    for (index, input_bytes, final_bytes) in [
        (0, [3, 8, 36, 137], [16, 23, 48, 137]),
        (1, [8, 36, 3, 179], [23, 48, 16, 179]),
        (2, [36, 3, 8, 97], [48, 16, 23, 97]),
    ] {
        if index == 1 {
            session.select_outputs(both.clone()).unwrap();
        } else if index == 2 {
            session.select_outputs(single.clone()).unwrap();
        }
        let descriptor = frame(1, 1, index);
        session
            .submit_outputs(descriptor, input_bytes.to_vec())
            .unwrap();
        let batch = loop {
            if let Some(batch) = session.poll_outputs_completed().unwrap() {
                break batch;
            }
            std::thread::yield_now();
        };
        assert_eq!(batch.descriptor, descriptor);
        let mut expected = vec![("corrected", last, last_desc, final_bytes)];
        if index == 1 {
            expected.insert(0, ("exposed", first, first_desc, [2, 9, 1, 179]));
        }
        assert_eq!(batch.outputs.len(), expected.len());
        for (result, (name, id, desc, bytes)) in batch.outputs.iter().zip(expected) {
            assert_eq!(result.name, name);
            assert_eq!(result.resource, OutputResource::Texture(id));
            let GraphOutputValue::Texture { descriptor, pixels } = &result.value else {
                panic!("{name} must be a texture");
            };
            assert_eq!(*descriptor, desc, "{name} at frame {index}");
            assert_eq!(pixels.as_slice(), bytes, "{name} at frame {index}");
        }
    }
}

#[test]
fn a_later_shuffle_keeps_the_shared_exposure_writer_on_a_fresh_backend() {
    let descriptor = frame(17, 13, 0);
    let pixels: Vec<_> = (0..17 * 13)
        .flat_map(|i| {
            let v = (i % 64) as u8;
            [v + 1, 100 - v, v + 20, 143]
        })
        .collect();
    let build = || {
        let (mut graph, input) = source(descriptor, &pixels);
        let first = graph
            .attach(ExposureNode::new(input, Exposure::new(1.0).unwrap()))
            .unwrap();
        let second = graph
            .attach(GammaNode::new(first, Gamma::new(1.0).unwrap()))
            .unwrap();
        let route = ChannelShuffle::identity().with_red(ShuffleSource::Secondary(RgbaChannel::Red));
        let output = graph
            .attach(ShuffleNode::new(second, route).with_secondary(first))
            .unwrap();
        (graph, input, first, second, output)
    };
    let (graph, input, first, second, output) = build();
    let (mut plan, _) = graph.finish().unwrap().optimize_for(output).unwrap();
    plan.fuse_pointwise();
    let [
        Pass::Upload { texture, data },
        Pass::Compute(expose),
        Pass::Compute(gamma),
        Pass::Compute(shuffle),
    ] = plan.passes()
    else {
        panic!("both readers need the exposure writer: {:?}", plan.passes());
    };
    assert_eq!(*texture, input);
    assert_eq!(*data, pixels);
    for (pass, shader, read, write) in [
        (expose, "motionforge.exposure", input, first),
        (gamma, "motionforge.gamma", first, second),
    ] {
        assert_eq!(pass.shader.as_str(), shader);
        assert_eq!(pass.reads, [read]);
        assert_eq!(pass.writes, [write]);
        assert_eq!(pass.workgroups, [2, 1, 1]);
        assert_eq!(pass.parameters[..4], 1.0_f32.to_le_bytes());
    }
    assert_eq!(shuffle.shader.as_str(), "motionforge.shuffle.dual");
    assert_eq!(shuffle.reads, [second, first]);
    assert_eq!(shuffle.writes, [output]);
    assert_eq!(shuffle.workgroups, [2, 1, 1]);
    assert_eq!(
        shuffle.parameters,
        [4, 1, 2, 3].map(u32::to_le_bytes).concat()
    );

    let (graph, input, _, _, output) = build();
    let image = graph.texture_desc(output).unwrap();
    let Some(mut session) = session_or_skip(GraphSession::new(graph, input, output, 1)) else {
        return;
    };
    let expected: Vec<_> = pixels
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| [p[0] * 2, p[1] * 2, p[2] * 2, p[3]])
        .collect();
    let result = session.process(descriptor, pixels).unwrap();
    assert_eq!(
        result.descriptor,
        FrameDesc {
            image,
            ..descriptor
        }
    );
    assert_eq!(result.pixels, expected);
}
