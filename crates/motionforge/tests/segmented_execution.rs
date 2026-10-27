use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, ComputePass, Extent, ExternalInferencePass,
    ExternalOperationIdentity, ExternalTensorBinding, InferencePlacement, PixelFormat,
    ProviderKind, ProviderPolicy, RenderGraph, SegmentedEvent, SegmentedExecutor, ShaderId,
    TensorDescriptor, TensorLayout, TensorMemory, TensorResource, TensorShape, TextureDesc,
    TextureUsage, Timestamp,
};

fn frame() -> motionforge::FrameDesc {
    motionforge::FrameDesc {
        image: TextureDesc::rgba8_2d(1, 1, TextureUsage::STORAGE | TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    }
}

#[test]
fn facade_exposes_segmented_execution_without_internal_crate_imports() {
    let mut graph = RenderGraph::new();
    let texture = graph
        .create_texture(TextureDesc {
            dimension: motionforge::ResourceDimension::D2,
            extent: Extent {
                width: 1,
                height: 1,
                depth: 1,
            },
            format: PixelFormat::Rgba8,
            usage: TextureUsage::STORAGE | TextureUsage::SAMPLED,
            mip_levels: 1,
            array_layers: 1,
        })
        .unwrap();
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
        scalar: motionforge::ScalarType::F32,
        shape: TensorShape::Static(vec![1, 1, 1, 1]),
        layout: TensorLayout::NHWC,
        strides: vec![4, 4, 4, 4],
        alignment: 4,
        memory: TensorMemory::Host,
    };
    let input = graph
        .import_tensor(TensorResource::new("input", descriptor.clone()))
        .unwrap();
    let output = graph
        .create_tensor(TensorResource::new("output", descriptor.clone()))
        .unwrap();
    graph
        .add_external_inference_pass(ExternalInferencePass {
            label: "inference".into(),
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

    let plan = graph.finish().unwrap();
    let mut executor = SegmentedExecutor::new(
        motionforge::testing::TraceBackend::new(),
        motionforge::testing::TraceExternalExecutor::new(),
    );
    let execution = executor.execute(&frame(), &plan).unwrap();

    assert_eq!(execution.external_invocations(), 1);
    assert_eq!(
        execution.events()[1],
        SegmentedEvent::StagingReadback {
            label: "inference".into(),
        }
    );
}
