use fluxen::{
    graph::{
        ComputePass, ExternalExecutionState, ExternalInferencePass, ExternalOperationIdentity,
        ExternalTensorBinding, GraphError, ImageToTensorNode, InferencePlacement, Pass, PlanStep,
        ProviderKind, ProviderPolicy, RenderGraph, ScalarType, SegmentedEvent,
        SegmentedExecutionError, SegmentedExecutor, ShaderId, TensorConversionKind,
        TensorDescriptor, TensorId, TensorLayout, TensorMemory, TensorResource, TensorShape,
    },
    prelude::{
        AlphaMode, ColorMetadata, ColorSpace, FrameDesc, TextureDesc, TextureUsage, Timestamp,
    },
    testing::{TraceBackend, TraceEvent, TraceExternalExecutor},
};

fn frame() -> FrameDesc {
    FrameDesc {
        image: TextureDesc::rgba8_2d(1, 1, TextureUsage::STORAGE | TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    }
}

fn inference(graph: &mut RenderGraph, input: TensorId, label: &str) -> TensorId {
    let descriptor = graph.tensor_descriptor(input).unwrap().clone();
    let output = graph
        .create_tensor(TensorResource::new(label, descriptor.clone()))
        .unwrap();
    graph
        .add_external_inference_pass(ExternalInferencePass {
            label: label.into(),
            operation: "test.inference".into(),
            identity: ExternalOperationIdentity {
                model_hash: [3; 32],
                signature_hash: [4; 32],
                runtime_abi: "trace-1".into(),
            },
            inputs: vec![ExternalTensorBinding {
                name: "input".into(),
                tensor: input,
                descriptor: descriptor.clone(),
            }],
            outputs: vec![ExternalTensorBinding {
                name: "output".into(),
                tensor: output,
                descriptor,
            }],
            provider: ProviderPolicy::required(ProviderKind::Cpu),
            placement: InferencePlacement::HostStaging,
        })
        .unwrap();
    output
}

#[test]
fn provider_failure_retires_the_lease_and_retry_executes_the_suffix() {
    let mut graph = RenderGraph::new();
    let texture = graph.create_texture(frame().image).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "prefix".into(),
            shader: ShaderId::new("test.prefix"),
            reads: vec![],
            writes: vec![texture],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let descriptor = TensorDescriptor {
        scalar: ScalarType::F32,
        shape: TensorShape::Static(vec![1, 1, 1, 1]),
        layout: TensorLayout::NHWC,
        strides: vec![4, 4, 4, 4],
        alignment: 4,
        memory: TensorMemory::Host,
    };
    let input = graph
        .import_tensor(TensorResource::new("input", descriptor))
        .unwrap();
    inference(&mut graph, input, "inference");

    graph
        .add_compute_pass(ComputePass {
            label: "suffix".into(),
            shader: ShaderId::new("test.suffix"),
            reads: vec![texture],
            writes: vec![],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let mut backend = TraceBackend::new();
    let mut provider = TraceExternalExecutor::new();
    provider.fail_next();
    let mut executor = SegmentedExecutor::new(&mut backend, &mut provider);

    let prefix = SegmentedEvent::GpuSubmitted { segment: 0 };
    let read = SegmentedEvent::StagingReadback {
        label: "inference".into(),
    };
    let invoke = SegmentedEvent::ExternalInvoked {
        label: "inference".into(),
    };
    let retire = SegmentedEvent::ResourcesRetired {
        label: "inference".into(),
    };
    let Err(SegmentedExecutionError::External { report, .. }) = executor.execute(&frame(), &plan)
    else {
        panic!("expected the injected provider failure");
    };
    assert_eq!(report.state(), ExternalExecutionState::Failed);
    assert_eq!(report.gpu_submissions(), 1);
    assert_eq!(report.external_invocations(), 1);
    assert_eq!(report.retired_leases(), 1);
    assert_eq!(
        report.events(),
        &[prefix.clone(), read.clone(), invoke.clone(), retire.clone()]
    );
    let encoded = |label: &str| TraceEvent::EncodePass {
        kind: "compute",
        label: label.into(),
    };
    assert_eq!(
        executor.backend().events(),
        &[
            TraceEvent::BeginFrame { index: 0 },
            encoded("prefix"),
            TraceEvent::Submit { index: 0 },
        ]
    );

    executor.backend_mut().clear_events();
    let retry = executor.execute(&frame(), &plan).unwrap();
    assert_eq!(retry.state(), ExternalExecutionState::Completed);
    assert_eq!(retry.gpu_submissions(), 2);
    assert_eq!(retry.external_invocations(), 1);
    assert_eq!(retry.retired_leases(), 1);
    assert_eq!(
        retry.events(),
        &[
            prefix,
            read,
            invoke,
            SegmentedEvent::StagingUpload {
                label: "inference".into()
            },
            retire,
            SegmentedEvent::GpuSubmitted { segment: 2 },
        ]
    );
    assert_eq!(
        backend.events(),
        &[
            TraceEvent::BeginFrame { index: 1 },
            encoded("prefix"),
            TraceEvent::Submit { index: 1 },
            TraceEvent::BeginFrame { index: 2 },
            encoded("suffix"),
            TraceEvent::Submit { index: 2 },
        ]
    );
}

fn rgba_tensor() -> TensorDescriptor {
    TensorDescriptor {
        scalar: ScalarType::F32,
        shape: TensorShape::Static(vec![1, 1, 1, 4]),
        layout: TensorLayout::NHWC,
        strides: vec![16, 16, 16, 4],
        alignment: 16,
        memory: TensorMemory::Host,
    }
}

#[test]
fn tensor_pruning_executes_only_the_selected_dependency_chain() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_tensor(TensorResource::new("input", rgba_tensor()))
        .unwrap();
    let intermediate = inference(&mut graph, input, "prepare");
    inference(&mut graph, input, "unused");
    let output = inference(&mut graph, intermediate, "selected");
    let plan = graph.finish().unwrap();
    let (selected, report) = plan.optimize_for_tensor(output).unwrap();
    assert_eq!(report.original_passes, 3);
    assert_eq!(report.retained_passes, 2);
    let [
        Pass::ExternalInference(first),
        Pass::ExternalInference(last),
    ] = selected.passes()
    else {
        panic!("expected exactly the two selected inference passes");
    };
    assert_eq!(first.inputs[0].tensor, input);
    assert_eq!(first.outputs[0].tensor, intermediate);
    assert_eq!(last.inputs[0].tensor, intermediate);
    assert_eq!(last.outputs[0].tensor, output);
    assert_eq!(last.outputs[0].descriptor, rgba_tensor());

    let mut executor = SegmentedExecutor::new(TraceBackend::new(), TraceExternalExecutor::new());
    let execution = executor.execute(&frame(), &selected).unwrap();
    let invoked: Vec<_> = execution
        .events()
        .iter()
        .filter_map(|event| match event {
            SegmentedEvent::ExternalInvoked { label } => Some(label.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(invoked, ["prepare", "selected"]);
    assert_eq!(selected.steps().len(), 2);
    assert_eq!(selected.segments().len(), 2);
}

#[test]
fn tensor_pruning_keeps_the_upload_for_an_image_conversion_output() {
    let mut graph = RenderGraph::new();
    let texture = graph
        .import_texture(TextureDesc::rgba8_2d(
            1,
            1,
            TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
        ))
        .unwrap();
    let upload = graph.add_upload(texture, vec![1, 2, 3, 4]).unwrap();
    let output = graph
        .attach(ImageToTensorNode::new(texture, rgba_tensor()))
        .unwrap();
    inference(&mut graph, output, "unused");
    let (selected, _) = graph.finish().unwrap().optimize_for_tensor(output).unwrap();
    assert_eq!(selected.pass_ids(), &[upload]);
    let mut steps = selected.steps();
    assert_eq!(steps.len(), 2);
    let first = steps.next().unwrap();
    let Some(PlanStep::TensorConversion { conversion, .. }) = steps.next() else {
        panic!("expected upload followed by conversion");
    };
    assert_eq!(first.pass_id(), Some(upload));
    assert_eq!(conversion.kind, TensorConversionKind::ImageToTensor);
    assert_eq!(conversion.texture, texture);
    assert_eq!(conversion.tensor, output);
    assert_eq!(
        selected.tensor_conversions(),
        std::slice::from_ref(conversion)
    );
}

#[test]
fn tensor_pruning_distinguishes_imported_unproduced_and_unknown_outputs() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_tensor(TensorResource::new("input", rgba_tensor()))
        .unwrap();
    let unused = graph
        .create_tensor(TensorResource::new("unproduced", rgba_tensor()))
        .unwrap();
    let foreign = RenderGraph::new()
        .import_tensor(TensorResource::new("foreign", rgba_tensor()))
        .unwrap();
    inference(&mut graph, input, "unused");
    let plan = graph.finish().unwrap();
    assert!(matches!(
        plan.clone().optimize_for_tensor(foreign),
        Err(GraphError::UnknownTensor { tensor }) if tensor == foreign
    ));
    assert!(matches!(
        plan.clone().optimize_for_tensor(unused),
        Err(GraphError::TensorOutputNotProduced { tensor }) if tensor == unused
    ));
    let (selected, _) = plan.optimize_for_tensor(input).unwrap();
    assert!(selected.steps().is_empty());
    assert!(selected.segments().is_empty());
}

#[test]
fn pruned_plan_keeps_graph_ids_when_execution_reorders_passes() {
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(1, 1, TextureUsage::COPY_DST | TextureUsage::COPY_SRC);
    let source = graph.create_texture(desc).unwrap();
    let copied = graph.create_texture(desc).unwrap();
    let unused = graph.create_texture(desc).unwrap();
    let copy = graph.add_texture_copy(source, copied).unwrap();
    graph.add_upload(unused, vec![0; 4]).unwrap();
    let upload = graph.add_upload(source, vec![1, 2, 3, 4]).unwrap();
    let tensor = graph
        .attach(ImageToTensorNode::new(copied, rgba_tensor()))
        .unwrap();

    let (mut plan, _) = graph.finish().unwrap().optimize_for_tensor(tensor).unwrap();
    let expected_steps = [(2, Some(upload)), (0, Some(copy)), (3, None)];
    let check_views = |plan: &fluxen::graph::RenderPlan, expected: &[u8]| {
        assert_eq!(plan.pass_ids(), &[upload, copy]);
        let mut steps = plan.steps();
        let actual: Vec<_> = steps
            .clone()
            .map(|step| (step.id().index(), step.pass_id()))
            .collect();
        assert_eq!(actual, expected_steps);
        assert!(matches!(
            plan.passes(),
            [Pass::Upload { texture, data }, Pass::CopyTexture { source: from, destination }]
            if *texture == source && data == expected && *from == source && *destination == copied
        ));
        assert_eq!(steps.len(), 3);
        assert!(steps.get(3).is_none());
        let Some(PlanStep::Pass { pass: first, .. }) = steps.next() else {
            panic!("expected the retained upload");
        };
        assert!(steps.get(usize::MAX).is_none());
        assert_eq!(steps.get(0).unwrap().pass_id(), Some(copy));
        assert_eq!(steps.get(1).unwrap().id().index(), 3);
        let Some(PlanStep::TensorConversion { conversion, .. }) = steps.next_back() else {
            panic!("expected a trailing conversion");
        };
        assert_eq!(steps.len(), 1);
        assert!(steps.get(1).is_none());
        let Some(PlanStep::Pass { pass: second, .. }) = steps.next() else {
            panic!("expected the retained copy");
        };
        assert!(steps.is_empty());
        assert!(steps.get(0).is_none());
        assert!(steps.next_back().is_none());
        assert!(steps.next().is_none());
        assert!(std::ptr::eq(first, &plan.passes()[0]));
        assert!(std::ptr::eq(second, &plan.passes()[1]));
        assert!(std::ptr::eq(conversion, &plan.tensor_conversions()[0]));
        assert_eq!((conversion.texture, conversion.tensor), (copied, tensor));
        assert_eq!(plan.tensor_conversions(), std::slice::from_ref(conversion));
    };

    check_views(&plan, &[1, 2, 3, 4]);
    assert_eq!(plan.take_upload(source).unwrap(), [1, 2, 3, 4]);
    check_views(&plan, &[]);
    assert!(
        plan.replace_upload(source, vec![5, 6, 7, 8])
            .unwrap()
            .is_empty()
    );
    check_views(&plan, &[5, 6, 7, 8]);
}

#[test]
fn tensor_declarations_keep_attachment_order_when_execution_reorders_conversions() {
    use fluxen::graph::{BackendCapabilities, OutputResource, RenderPlan};

    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(1, 1, TextureUsage::COPY_DST | TextureUsage::COPY_SRC);
    let early = graph.create_texture(desc).unwrap();
    let late = graph.create_texture(desc).unwrap();
    let copied = graph.create_texture(desc).unwrap();
    let unused = graph.create_texture(desc).unwrap();

    // The copy depends on the final upload, so the last conversion must execute first.
    graph.add_texture_copy(late, copied).unwrap();
    let convert = |texture| ImageToTensorNode::new(texture, rgba_tensor());
    let first = graph.attach(convert(copied)).unwrap();
    let discarded = graph.attach(convert(copied)).unwrap();
    graph.add_upload(unused, vec![0; 4]).unwrap();
    graph.add_upload(early, vec![1; 4]).unwrap();
    let last = graph.attach(convert(early)).unwrap();
    graph.add_upload(late, vec![2; 4]).unwrap();

    let mut plan = graph.finish().unwrap();
    let declarations = |plan: &RenderPlan| {
        plan.tensor_conversions()
            .iter()
            .map(|conversion| conversion.tensor)
            .collect::<Vec<_>>()
    };
    let schedule = |plan: &RenderPlan| {
        plan.steps()
            .filter_map(|step| match step {
                PlanStep::TensorConversion { id, conversion } => {
                    let owner = plan
                        .tensor_conversions()
                        .iter()
                        .find(|item| item.tensor == conversion.tensor)
                        .unwrap();
                    assert!(std::ptr::eq(conversion, owner));
                    Some((id.index(), conversion.tensor))
                }
                PlanStep::Pass { .. } => None,
            })
            .collect::<Vec<_>>()
    };
    let expected = [first, discarded, last];
    let execution = [(5, last), (1, first), (2, discarded)];
    assert_eq!(declarations(&plan), expected);
    assert_eq!(schedule(&plan), execution);
    let capabilities = BackendCapabilities {
        dimensions: &[],
        formats: &[],
        max_additional_sampled_resources: 0,
        supports_native_shaders: false,
    };
    let key = plan.cache_key(capabilities);
    assert_eq!(plan.replace_upload(late, vec![3; 4]).unwrap(), [2; 4]);
    assert_eq!(declarations(&plan), expected);
    assert_eq!(plan.cache_key(capabilities), key);
    assert_eq!(plan.take_upload(late).unwrap(), [3; 4]);
    assert_eq!(declarations(&plan), expected);
    assert_eq!(schedule(&plan), execution);
    plan.replace_upload(late, vec![4; 4]).unwrap();
    assert_eq!(plan.cache_key(capabilities), key);

    let (selected, _) = plan
        .optimize_for_outputs(&[OutputResource::Tensor(last), OutputResource::Tensor(first)])
        .unwrap();
    assert_eq!(declarations(&selected), [first, last]);
    assert_eq!(schedule(&selected), [(5, last), (1, first)]);
}
