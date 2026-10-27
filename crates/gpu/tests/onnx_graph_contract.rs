use motionforge_core::{ScalarType, TensorLayout};
use motionforge_gpu::{
    ExternalInferencePass, ExternalOperationIdentity, ExternalTensorBinding, InferencePlacement,
    Pass, ProviderKind, ProviderPolicy, RenderGraph, TensorDescriptor, TensorMemory,
    TensorResource, TensorShape, TraceBackend,
};

fn descriptor(scalar: ScalarType, layout: TensorLayout, alignment: usize) -> TensorDescriptor {
    TensorDescriptor {
        scalar,
        shape: TensorShape::Static(vec![1, 2, 2, 3]),
        layout,
        strides: vec![48, 24, 12, 4],
        alignment,
        memory: TensorMemory::Host,
    }
}

fn identity(model_byte: u8, signature_byte: u8) -> ExternalOperationIdentity {
    ExternalOperationIdentity {
        model_hash: [model_byte; 32],
        signature_hash: [signature_byte; 32],
        runtime_abi: "ort-2".into(),
    }
}

fn pass(
    input: motionforge_gpu::TensorId,
    output: motionforge_gpu::TensorId,
    input_descriptor: TensorDescriptor,
    output_descriptor: TensorDescriptor,
    model_byte: u8,
    provider: ProviderPolicy,
    placement: InferencePlacement,
) -> ExternalInferencePass {
    ExternalInferencePass {
        label: "onnx.inference".into(),
        operation: "onnx.test".into(),
        identity: identity(model_byte, 0x22),
        inputs: vec![ExternalTensorBinding {
            name: "image".into(),
            tensor: input,
            descriptor: input_descriptor,
        }],
        outputs: vec![ExternalTensorBinding {
            name: "probabilities".into(),
            tensor: output,
            descriptor: output_descriptor,
        }],
        provider,
        placement,
    }
}

fn graph_with_pass(
    model_byte: u8,
    provider: ProviderPolicy,
    placement: InferencePlacement,
) -> motionforge_gpu::RenderPlan {
    let mut graph = RenderGraph::new();
    let input_descriptor = descriptor(ScalarType::F32, TensorLayout::NHWC, 16);
    let output_descriptor = input_descriptor.clone();
    let input = graph
        .import_tensor(TensorResource::new("input", input_descriptor.clone()))
        .unwrap();
    let output = graph
        .create_tensor(TensorResource::new("output", output_descriptor.clone()))
        .unwrap();
    graph
        .add_external_inference_pass(pass(
            input,
            output,
            input_descriptor,
            output_descriptor,
            model_byte,
            provider,
            placement,
        ))
        .unwrap();
    graph.finish().unwrap()
}

#[test]
fn accepts_static_f32_contiguous_tensor_descriptor() {
    let descriptor = descriptor(ScalarType::F32, TensorLayout::NHWC, 16);

    descriptor
        .validate()
        .expect("static F32 descriptor must be valid");
    assert_eq!(descriptor.shape, TensorShape::Static(vec![1, 2, 2, 3]));
    assert_eq!(descriptor.strides, vec![48, 24, 12, 4]);
    assert_eq!(descriptor.alignment, 16);
    assert_eq!(descriptor.memory, TensorMemory::Host);
}

#[test]
fn rejects_invalid_shape_scalar_layout_and_alignment_contracts() {
    let cases = [
        (
            "zero dimension",
            TensorDescriptor {
                shape: TensorShape::Static(vec![1, 0, 2, 3]),
                ..descriptor(ScalarType::F32, TensorLayout::NHWC, 16)
            },
        ),
        (
            "unsupported scalar",
            descriptor(ScalarType::U16, TensorLayout::NHWC, 16),
        ),
        (
            "non-contiguous layout",
            TensorDescriptor {
                strides: vec![48, 32, 12, 4],
                ..descriptor(ScalarType::F32, TensorLayout::NHWC, 16)
            },
        ),
        (
            "invalid alignment",
            descriptor(ScalarType::F32, TensorLayout::NHWC, 3),
        ),
    ];

    for (name, descriptor) in cases {
        assert!(
            descriptor.validate().is_err(),
            "{name} descriptor must be rejected"
        );
    }
}

#[test]
fn rejects_duplicate_or_empty_named_bindings() {
    let mut graph = RenderGraph::new();
    let descriptor = descriptor(ScalarType::F32, TensorLayout::NHWC, 16);
    let input = graph
        .import_tensor(TensorResource::new("input", descriptor.clone()))
        .unwrap();
    let output = graph
        .create_tensor(TensorResource::new("output", descriptor.clone()))
        .unwrap();

    let mut duplicate = pass(
        input,
        output,
        descriptor.clone(),
        descriptor.clone(),
        0x11,
        ProviderPolicy::required(ProviderKind::Cpu),
        InferencePlacement::HostStaging,
    );
    duplicate.outputs[0].name = "image".into();
    assert!(
        graph.add_external_inference_pass(duplicate).is_err(),
        "input/output binding names must be globally unique"
    );

    let mut empty = pass(
        input,
        output,
        descriptor.clone(),
        descriptor,
        0x12,
        ProviderPolicy::required(ProviderKind::Cpu),
        InferencePlacement::HostStaging,
    );
    empty.inputs[0].name.clear();
    assert!(
        graph.add_external_inference_pass(empty).is_err(),
        "empty binding names must be rejected"
    );
}

#[test]
fn rejects_missing_tensor_resources_and_descriptor_mismatches() {
    let mut graph = RenderGraph::new();
    let tensor_descriptor = descriptor(ScalarType::F32, TensorLayout::NHWC, 16);
    let mut other_graph = RenderGraph::new();
    let foreign = other_graph
        .import_tensor(TensorResource::new("foreign", tensor_descriptor.clone()))
        .unwrap();
    let output = graph
        .create_tensor(TensorResource::new("output", tensor_descriptor.clone()))
        .unwrap();

    assert!(
        graph
            .add_external_inference_pass(pass(
                foreign,
                output,
                tensor_descriptor.clone(),
                tensor_descriptor.clone(),
                0x11,
                ProviderPolicy::required(ProviderKind::Cpu),
                InferencePlacement::HostStaging,
            ))
            .is_err(),
        "a binding from another graph must not be accepted"
    );

    let input = graph
        .import_tensor(TensorResource::new("input", tensor_descriptor.clone()))
        .unwrap();
    let mismatched = descriptor(ScalarType::F32, TensorLayout::NCHW, 16);
    assert!(
        graph
            .add_external_inference_pass(pass(
                input,
                output,
                mismatched,
                tensor_descriptor,
                0x12,
                ProviderPolicy::required(ProviderKind::Cpu),
                InferencePlacement::HostStaging,
            ))
            .is_err(),
        "binding descriptors must match their graph resources"
    );
}

#[test]
fn rejects_input_output_aliasing() {
    let mut graph = RenderGraph::new();
    let descriptor = descriptor(ScalarType::F32, TensorLayout::NHWC, 16);
    let tensor = graph
        .import_tensor(TensorResource::new("tensor", descriptor.clone()))
        .unwrap();

    assert!(
        graph
            .add_external_inference_pass(pass(
                tensor,
                tensor,
                descriptor.clone(),
                descriptor,
                0x11,
                ProviderPolicy::required(ProviderKind::Cpu),
                InferencePlacement::HostStaging,
            ))
            .is_err(),
        "an external inference output must not alias an input tensor"
    );
}

#[test]
fn orders_external_inference_dependencies_and_retains_the_selected_output() {
    let mut graph = RenderGraph::new();
    let descriptor = descriptor(ScalarType::F32, TensorLayout::NHWC, 16);
    let input = graph
        .import_tensor(TensorResource::new("input", descriptor.clone()))
        .unwrap();
    let intermediate = graph
        .create_tensor(TensorResource::new("intermediate", descriptor.clone()))
        .unwrap();
    let output = graph
        .create_tensor(TensorResource::new("output", descriptor.clone()))
        .unwrap();

    let first = pass(
        input,
        intermediate,
        descriptor.clone(),
        descriptor.clone(),
        0x11,
        ProviderPolicy::required(ProviderKind::Cpu),
        InferencePlacement::HostStaging,
    );
    let mut second = pass(
        intermediate,
        output,
        descriptor.clone(),
        descriptor,
        0x22,
        ProviderPolicy::required(ProviderKind::Cpu),
        InferencePlacement::HostStaging,
    );
    second.label = "onnx.suffix".into();

    graph
        .add_external_inference_pass(second)
        .expect("the graph should accept the dependency before ordering");
    graph
        .add_external_inference_pass(first)
        .expect("the graph should accept the producer declared later");

    let plan = graph
        .finish()
        .expect("external tensor dependencies must be schedulable");
    let labels = plan
        .passes()
        .iter()
        .map(|pass| match pass {
            Pass::ExternalInference(pass) => pass.label.as_str(),
            other => panic!("unexpected pass in external dependency plan: {other:?}"),
        })
        .collect::<Vec<_>>();
    assert_eq!(labels, ["onnx.inference", "onnx.suffix"]);
    assert!(
        plan.tensor(output).is_some(),
        "selected output must remain live"
    );
}

#[test]
fn cache_key_changes_with_external_model_identity_provider_and_placement() {
    let capabilities = TraceBackend::new().capabilities();
    let baseline = graph_with_pass(
        0x11,
        ProviderPolicy::required(ProviderKind::Cpu),
        InferencePlacement::HostStaging,
    );
    let different_model = graph_with_pass(
        0x12,
        ProviderPolicy::required(ProviderKind::Cpu),
        InferencePlacement::HostStaging,
    );
    let different_provider = graph_with_pass(
        0x11,
        ProviderPolicy::required(ProviderKind::CoreMl),
        InferencePlacement::HostStaging,
    );
    let different_placement = graph_with_pass(
        0x11,
        ProviderPolicy::required(ProviderKind::Cpu),
        InferencePlacement::DeviceInterop,
    );

    let key = baseline.cache_key(capabilities);
    assert_ne!(key, different_model.cache_key(capabilities));
    assert_ne!(key, different_provider.cache_key(capabilities));
    assert_ne!(key, different_placement.cache_key(capabilities));
}
