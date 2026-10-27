use motionforge::graph::{
    ExternalInferencePass, ExternalOperationIdentity, ExternalTensorBinding, InferencePlacement,
    ProviderKind, ProviderPolicy, RenderGraph, TensorDescriptor, TensorMemory, TensorResource,
    TensorShape,
};
use motionforge::{ScalarType, TensorLayout};

#[test]
fn facade_exposes_neutral_external_inference_graph_contract() {
    let descriptor = TensorDescriptor {
        scalar: ScalarType::F32,
        shape: TensorShape::Static(vec![1, 1, 1, 4]),
        layout: TensorLayout::NHWC,
        strides: vec![16, 16, 16, 4],
        alignment: 16,
        memory: TensorMemory::Host,
    };
    let mut graph = RenderGraph::new();
    let input = graph
        .import_tensor(TensorResource::new("input", descriptor.clone()))
        .unwrap();
    let output = graph
        .create_tensor(TensorResource::new("output", descriptor.clone()))
        .unwrap();

    graph
        .add_external_inference_pass(ExternalInferencePass {
            label: "onnx.facade-contract".into(),
            operation: "onnx.test".into(),
            identity: ExternalOperationIdentity {
                model_hash: [0x11; 32],
                signature_hash: [0x22; 32],
                runtime_abi: "ort-2".into(),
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
    assert_eq!(plan.passes().len(), 1);
}
