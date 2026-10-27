use motionforge_gpu::{
    ExternalInferencePass, ExternalTensorBinding, InferencePlacement as GraphPlacement,
    ProviderKind as GraphProvider, ProviderPolicy as GraphProviderPolicy, RenderGraph,
    TensorDescriptor, TensorMemory, TensorResource, TensorShape,
};
use motionforge_onnx::{InferenceError, OnnxExternalExecutor, ProviderKind};

fn graph_descriptor() -> TensorDescriptor {
    TensorDescriptor {
        scalar: motionforge_core::ScalarType::F32,
        shape: TensorShape::Static(vec![1, 1, 2, 1]),
        layout: motionforge_core::TensorLayout::NHWC,
        strides: vec![8, 8, 4, 4],
        alignment: 4,
        memory: TensorMemory::Host,
    }
}

fn graph_pass(provider: GraphProviderPolicy, placement: GraphPlacement) -> ExternalInferencePass {
    let descriptor = graph_descriptor();
    ExternalInferencePass {
        label: "onnx.zero-copy-contract".into(),
        operation: "onnx.inference".into(),
        identity: motionforge_gpu::ExternalOperationIdentity {
            model_hash: [7; 32],
            signature_hash: [8; 32],
            runtime_abi: "test".into(),
        },
        inputs: vec![ExternalTensorBinding {
            name: "input".into(),
            tensor: motionforge_gpu::TensorId::from_raw(0),
            descriptor: descriptor.clone(),
        }],
        outputs: vec![ExternalTensorBinding {
            name: "output".into(),
            tensor: motionforge_gpu::TensorId::from_raw(1),
            descriptor,
        }],
        provider,
        placement,
    }
}

#[test]
fn cpu_adapter_advertises_host_staging_without_device_interop() {
    let capabilities = OnnxExternalExecutor::cpu_capabilities();

    assert_eq!(capabilities.provider, GraphProvider::Cpu);
    assert!(
        capabilities
            .memory
            .contains(&motionforge_gpu::ExternalMemoryKind::Host)
    );
    assert!(
        capabilities
            .memory
            .contains(&motionforge_gpu::ExternalMemoryKind::BackendStaging)
    );
    assert!(!capabilities.io_binding.inputs);
    assert!(!capabilities.io_binding.outputs);
    assert!(!capabilities.memory.iter().any(|memory| matches!(
        memory,
        motionforge_gpu::ExternalMemoryKind::WgpuBuffer
            | motionforge_gpu::ExternalMemoryKind::DawnBuffer
            | motionforge_gpu::ExternalMemoryKind::MetalBuffer
    )));
}

#[test]
fn strict_device_interop_is_rejected_before_runtime_execution() {
    let error = OnnxExternalExecutor::negotiate_graph_execution(
        &GraphProviderPolicy::required(GraphProvider::Cpu),
        GraphPlacement::DeviceInterop,
    )
    .expect_err("CPU host staging must not be accepted as strict device interop");

    assert!(matches!(
        error,
        InferenceError::Interop(motionforge_gpu::ZeroCopyError::CapabilityMissing { .. })
    ));
}

#[test]
fn preferred_device_interop_returns_explicit_host_staging_fallback() {
    let decision = OnnxExternalExecutor::negotiate_graph_execution(
        &GraphProviderPolicy::preferred(vec![GraphProvider::WebGpu, GraphProvider::Cpu]),
        GraphPlacement::DeviceInterop,
    )
    .expect("preferred interop must negotiate a host fallback");

    assert_eq!(decision.requested_placement, GraphPlacement::DeviceInterop);
    assert_eq!(decision.actual_placement, GraphPlacement::HostStaging);
    assert_eq!(decision.actual_provider, ProviderKind::Cpu);
    assert!(decision.fell_back);
    assert_eq!(decision.input_copies, 1);
    assert_eq!(decision.output_copies, 1);
}

#[test]
fn graph_contract_fixture_is_constructible_for_runtime_report_tests() {
    let mut graph = RenderGraph::new();
    let descriptor = graph_descriptor();
    let input = graph
        .import_tensor(TensorResource::new("input", descriptor.clone()))
        .unwrap();
    let output = graph
        .create_tensor(TensorResource::new("output", descriptor.clone()))
        .unwrap();
    let mut pass = graph_pass(
        GraphProviderPolicy::preferred(vec![GraphProvider::WebGpu, GraphProvider::Cpu]),
        GraphPlacement::DeviceInterop,
    );
    pass.inputs[0].tensor = input;
    pass.outputs[0].tensor = output;
    graph.add_external_inference_pass(pass).unwrap();
    assert_eq!(graph.finish().unwrap().passes().len(), 1);
}
