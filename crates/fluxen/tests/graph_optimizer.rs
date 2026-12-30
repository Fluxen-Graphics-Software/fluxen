use fluxen::{
    algorithms::shaders::EXPOSURE_WGSL,
    color::Exposure,
    graph::{
        ExposureNode, FusionBarrier, FusionCandidate, GraphParameterSnapshot, GraphParameterUpdate,
        GraphParameterValue, OutputResource, Pass, PointwiseFusionError, PointwiseOperation,
        RenderGraph, RenderPlan, TextureId,
    },
    prelude::{TextureDesc, TextureUsage},
    testing::TraceBackend,
};

fn exposure(input: TextureId, stops: f32) -> ExposureNode {
    ExposureNode::with_animatable_stops(input, Exposure::new(stops).unwrap())
}

fn exposure_bytes(stops: f32) -> [u8; 16] {
    let mut bytes = [0; 16];
    bytes[..4].copy_from_slice(&stops.to_ne_bytes());
    bytes
}

fn assert_dispatch(pass: &Pass, shader: &str, input: TextureId, output: TextureId, bytes: &[u8]) {
    let Pass::Compute(compute) = pass else {
        panic!("expected a compute pass for {shader}");
    };
    assert_eq!(compute.shader.as_str(), shader);
    assert_eq!(compute.reads, [input]);
    assert_eq!(compute.writes, [output]);
    assert_eq!(compute.workgroups, [2, 1, 1]);
    assert_eq!(compute.parameters, bytes);
}

#[test]
fn selecting_the_intermediate_preserves_both_exposures_and_final_only_fuses_them() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(17, 9, TextureUsage::SAMPLED))
        .unwrap();
    let unused = graph.attach(exposure(input, 3.0)).unwrap();
    let intermediate = graph.attach(exposure(input, 0.5)).unwrap();
    let output = graph.attach(exposure(intermediate, -0.5)).unwrap();
    let source = graph.finish().unwrap();
    let original = source.clone();
    let shader = source
        .shader_sources()
        .find_map(|(id, wgsl)| (wgsl == EXPOSURE_WGSL).then_some(id.as_str()))
        .expect("exposure node registers the exposure kernel");
    let namespace = shader.strip_suffix(".exposure").unwrap();
    let &[unused_pass, first, second] = source.pass_ids() else {
        panic!("expected three exposure passes");
    };
    let [unused_slot, first_slot, second_slot] = source.parameter_slots() else {
        panic!("expected one stops slot per exposure");
    };
    assert_eq!((first_slot.pass, first_slot.byte_offset), (first, 0));
    assert_eq!((second_slot.pass, second_slot.byte_offset), (second, 0));
    assert_dispatch(
        &source.passes()[0],
        shader,
        input,
        unused,
        &exposure_bytes(3.0),
    );
    assert_eq!(unused_slot.pass, unused_pass);
    let snapshot = GraphParameterSnapshot::try_new(vec![
        GraphParameterUpdate::new(first_slot.id, GraphParameterValue::F32(1.0)),
        GraphParameterUpdate::new(second_slot.id, GraphParameterValue::F32(-2.0)),
    ])
    .unwrap();
    let capabilities = TraceBackend::new().capabilities();
    let resolve = |plan: &RenderPlan, pass| {
        plan.resolve_parameter_bytes_for_pass(pass, &snapshot)
            .unwrap()
            .unwrap()
    };
    let select = |outputs: &[OutputResource]| {
        let (plan, report) = source.clone().optimize_for_outputs(outputs).unwrap();
        assert_eq!((report.original_passes, report.retained_passes), (3, 2));
        assert_eq!(plan.pass_ids(), [first, second]);
        assert_eq!(
            plan.steps()
                .map(|step| (step.id().index(), step.pass_id()))
                .collect::<Vec<_>>(),
            [(1, Some(first)), (2, Some(second))]
        );
        assert_eq!(plan.parameter_slots(), &source.parameter_slots()[1..]);
        plan
    };

    let mut separate = select(&[
        OutputResource::Texture(intermediate),
        OutputResource::Texture(output),
    ]);
    let explanation = separate.explain_pointwise_fusion();
    assert_eq!(
        explanation.barriers(),
        [FusionBarrier {
            first,
            second,
            reason: PointwiseFusionError::ResourceMismatch { first, second },
        }]
    );
    let separate_key = separate.cache_key(capabilities);
    let report = separate.fuse_pointwise();
    assert_eq!((report.barrier_pairs, report.fused_passes), (1, 0));
    for (pass, id, read, write, base, updated) in [
        (&separate.passes()[0], first, input, intermediate, 0.5, 1.0),
        (
            &separate.passes()[1],
            second,
            intermediate,
            output,
            -0.5,
            -2.0,
        ),
    ] {
        assert_dispatch(pass, shader, read, write, &exposure_bytes(base));
        assert_eq!(resolve(&separate, id), exposure_bytes(updated));
    }
    assert_eq!(separate.cache_key(capabilities), separate_key);

    let mut fused = select(&[OutputResource::Texture(output)]);
    assert_eq!(
        fused.explain_pointwise_fusion().candidates(),
        [FusionCandidate { first, second }]
    );
    let report = fused.fuse_pointwise();
    assert_eq!((report.fused_passes, report.fused_operations), (1, 2));
    assert_eq!(fused.pass_ids(), [first]);
    assert_eq!(fused.steps().len(), 1);
    let step = fused.steps().get(0).unwrap();
    assert_eq!((step.id().index(), step.pass_id()), (1, Some(first)));
    assert_eq!(
        fused.fused_operations(&first).unwrap(),
        [PointwiseOperation::Exposure, PointwiseOperation::Exposure]
    );
    let mut remapped = source.parameter_slots()[1..].to_vec();
    remapped[1].pass = first;
    remapped[1].byte_offset = 16;
    assert_eq!(fused.parameter_slots(), remapped);
    assert_dispatch(
        &fused.passes()[0],
        &format!("{namespace}.fused.exposure-exposure"),
        input,
        output,
        &[exposure_bytes(0.5), exposure_bytes(-0.5)].concat(),
    );
    let fused_key = fused.cache_key(capabilities);
    assert_eq!(
        resolve(&fused, first),
        [exposure_bytes(1.0), exposure_bytes(-2.0)].concat()
    );
    assert_eq!(fused.cache_key(capabilities), fused_key);
    assert_eq!(source, original);
}
