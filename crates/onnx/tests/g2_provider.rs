use motionforge_core::{
    AlphaMode, ColorMetadata, ColorSpace, Extent, FrameDesc, PixelFormat, ResourceDimension,
    TensorLayout as CoreTensorLayout, TextureDesc, TextureUsage, Timestamp,
};
use motionforge_gpu::{
    ExternalInferencePass, ExternalTensorBinding, HostTensorPayload,
    InferencePlacement as GraphPlacement, ProviderKind as GraphProvider,
    ProviderPolicy as GraphProviderPolicy, RenderGraph, SegmentedExecutor, TensorDescriptor,
    TensorMemory, TensorResource, TensorShape, TraceBackend,
};
use motionforge_onnx::{
    InferenceNode, InferencePlacement as OnnxPlacement, ModelDescriptor, OnnxExternalExecutor,
    OnnxModel, ProviderCapabilities, RuntimeConfig, Tensor, TensorBinding,
};
use std::{fs, path::PathBuf};

fn fixture_path(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "motionforge-add-relu-{}-{}.onnx",
        label,
        std::process::id()
    ));
    let model = add_relu_model();
    fs::write(&path, model).expect("write deterministic ONNX fixture");
    path
}

fn frame() -> FrameDesc {
    FrameDesc {
        index: 0,
        timestamp: Timestamp(0.0),
        image: TextureDesc {
            dimension: ResourceDimension::D2,
            extent: Extent {
                width: 1,
                height: 1,
                depth: 1,
            },
            format: PixelFormat::Rgba8,
            usage: TextureUsage::STORAGE,
            mip_levels: 1,
            array_layers: 1,
        },
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
    }
}

fn graph_tensor_descriptor() -> TensorDescriptor {
    TensorDescriptor {
        scalar: motionforge_core::ScalarType::F32,
        shape: TensorShape::Static(vec![1, 1, 2, 1]),
        layout: CoreTensorLayout::NHWC,
        strides: vec![8, 8, 4, 4],
        alignment: 4,
        memory: TensorMemory::Host,
    }
}

fn varint(mut value: u64, output: &mut Vec<u8>) {
    while value >= 0x80 {
        output.push((value as u8) | 0x80);
        value >>= 7;
    }
    output.push(value as u8);
}

fn field_varint(field: u32, value: u64, output: &mut Vec<u8>) {
    varint((field as u64) << 3, output);
    varint(value, output);
}

fn field_bytes(field: u32, bytes: &[u8], output: &mut Vec<u8>) {
    varint(((field as u64) << 3) | 2, output);
    varint(bytes.len() as u64, output);
    output.extend_from_slice(bytes);
}

fn string_field(field: u32, value: &str, output: &mut Vec<u8>) {
    field_bytes(field, value.as_bytes(), output);
}

fn tensor_shape(shape: &[u64]) -> Vec<u8> {
    let mut output = Vec::new();
    for dimension in shape {
        let mut dim = Vec::new();
        field_varint(1, *dimension, &mut dim);
        field_bytes(1, &dim, &mut output);
    }
    output
}

fn value_info(name: &str, shape: &[u64]) -> Vec<u8> {
    let mut tensor_type = Vec::new();
    field_varint(1, 1, &mut tensor_type);
    field_bytes(2, &tensor_shape(shape), &mut tensor_type);
    let mut type_proto = Vec::new();
    field_bytes(1, &tensor_type, &mut type_proto);
    let mut value = Vec::new();
    string_field(1, name, &mut value);
    field_bytes(2, &type_proto, &mut value);
    value
}

fn node(inputs: &[&str], output: &str, name: &str, op_type: &str) -> Vec<u8> {
    let mut value = Vec::new();
    for input in inputs {
        string_field(1, input, &mut value);
    }
    string_field(2, output, &mut value);
    string_field(3, name, &mut value);
    string_field(4, op_type, &mut value);
    value
}

fn initializer() -> Vec<u8> {
    let mut value = Vec::new();
    field_varint(1, 1, &mut value);
    field_varint(2, 1, &mut value);
    string_field(8, "bias", &mut value);
    value.extend_from_slice(&[0x22, 0x04, 0x00, 0x00, 0x80, 0x3f]);
    value
}

fn add_relu_model() -> Vec<u8> {
    let mut graph = Vec::new();
    field_bytes(
        1,
        &node(&["input", "bias"], "sum", "add", "Add"),
        &mut graph,
    );
    field_bytes(1, &node(&["sum"], "output", "relu", "Relu"), &mut graph);
    string_field(2, "add_relu", &mut graph);
    field_bytes(5, &initializer(), &mut graph);
    field_bytes(11, &value_info("input", &[1, 1, 2, 1]), &mut graph);
    field_bytes(12, &value_info("output", &[1, 1, 2, 1]), &mut graph);

    let mut opset = Vec::new();
    field_varint(2, 13, &mut opset);
    let mut model = Vec::new();
    field_varint(1, 8, &mut model);
    field_bytes(7, &graph, &mut model);
    field_bytes(8, &opset, &mut model);
    model
}

#[test]
fn runtime_policy_is_explicit_and_cpu_is_not_claimed_without_a_loaded_runtime() {
    let capabilities = ProviderCapabilities::unavailable([motionforge_onnx::ProviderKind::Cpu]);
    assert!(
        capabilities
            .supported()
            .contains(&motionforge_onnx::ProviderKind::Cpu)
    );
    assert!(capabilities.available().is_empty());
    assert_eq!(
        RuntimeConfig::from_env().unwrap().provider_policy,
        motionforge_onnx::ProviderPolicy::Auto
    );
}

#[test]
fn model_identity_includes_model_and_signature() {
    let model = ModelDescriptor::from_bytes("fixture", b"model");
    let input = TensorBinding::new("input", motionforge_onnx::TensorLayout::NHWC).unwrap();
    let node = InferenceNode::new(input)
        .with_output(TensorBinding::new("output", motionforge_onnx::TensorLayout::NHWC).unwrap());
    let identity = model.operation_identity(&node);
    assert_eq!(identity.model_hash, *model.model_hash().as_bytes());
    assert_ne!(identity.signature_hash, [0; 32]);
    assert_eq!(identity.runtime_abi, motionforge_onnx::RUNTIME_ABI);
}

#[test]
fn provider_adapter_is_an_external_executor_and_preserves_host_staging() {
    let model_path = fixture_path("adapter");
    let config = RuntimeConfig {
        runtime_path: std::env::var_os("MOTIONFORGE_ONNX_RUNTIME").map(PathBuf::from),
        provider_policy: motionforge_onnx::ProviderPolicy::required(
            motionforge_onnx::ProviderKind::Cpu,
        ),
        require_runtime: false,
    };
    let result = OnnxModel::load(&model_path, config);
    let Ok(model) = result else {
        let _ = fs::remove_file(model_path);
        return;
    };
    let node = InferenceNode::new(
        TensorBinding::new("input", motionforge_onnx::TensorLayout::NHWC).unwrap(),
    )
    .with_output(TensorBinding::new("output", motionforge_onnx::TensorLayout::NHWC).unwrap())
    .with_placement(OnnxPlacement::HostStaging);
    let adapter = OnnxExternalExecutor::new(model, node).unwrap();
    assert_eq!(adapter.provider(), motionforge_onnx::ProviderKind::Cpu);
    assert_eq!(adapter.placement(), OnnxPlacement::HostStaging);
    let _ = fs::remove_file(model_path);
}

#[test]
fn graph_segmented_executor_invokes_real_cpu_provider_with_typed_host_payloads() {
    let model_path = fixture_path("graph");
    let config = RuntimeConfig::from_env().unwrap();
    let model = match OnnxModel::load(&model_path, config) {
        Ok(model) => model,
        Err(error) if !std::env::var_os("MOTIONFORGE_REQUIRE_ONNX").is_some() => {
            eprintln!("SKIP: ONNX Runtime prerequisite unavailable: {error}");
            let _ = fs::remove_file(model_path);
            return;
        }
        Err(error) => panic!("MOTIONFORGE_REQUIRE_ONNX=1 requires graph inference: {error}"),
    };
    let node = InferenceNode::new(
        TensorBinding::new("input", motionforge_onnx::TensorLayout::NHWC).unwrap(),
    )
    .with_output(TensorBinding::new("output", motionforge_onnx::TensorLayout::NHWC).unwrap());
    let descriptor = graph_tensor_descriptor();
    let mut graph = RenderGraph::new();
    let input = graph
        .import_tensor(TensorResource::new("input", descriptor.clone()))
        .unwrap();
    let output = graph
        .create_tensor(TensorResource::new("output", descriptor.clone()))
        .unwrap();
    let pass = ExternalInferencePass {
        label: "onnx.add-relu".into(),
        operation: "onnx.inference".into(),
        identity: model.descriptor().operation_identity(&node),
        inputs: vec![ExternalTensorBinding {
            name: "input".into(),
            tensor: input,
            descriptor: descriptor.clone(),
        }],
        outputs: vec![ExternalTensorBinding {
            name: "output".into(),
            tensor: output,
            descriptor: descriptor.clone(),
        }],
        provider: GraphProviderPolicy::required(GraphProvider::Cpu),
        placement: GraphPlacement::HostStaging,
    };
    graph.add_external_inference_pass(pass).unwrap();
    let plan = graph.finish().unwrap();
    let payload = HostTensorPayload::new(
        input,
        descriptor,
        [-2.0_f32, 2.0]
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect(),
    )
    .unwrap();
    let mut executor = SegmentedExecutor::new(
        TraceBackend::new(),
        OnnxExternalExecutor::new(model, node).unwrap(),
    );
    let (_report, outputs) = executor
        .execute_host_staged(&frame(), &plan, &[payload])
        .unwrap();
    assert_eq!(outputs.len(), 1);
    let values = outputs[0]
        .bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_ne_bytes(*bytes))
        .collect::<Vec<_>>();
    assert_eq!(values, vec![0.0, 3.0]);
    let _ = fs::remove_file(model_path);
}

#[test]
fn model_bound_builder_attaches_named_outputs_and_is_atomic_on_rejection() {
    let model_path = fixture_path("model-bound-builder");
    let config = RuntimeConfig {
        runtime_path: std::env::var_os("MOTIONFORGE_ONNX_RUNTIME").map(PathBuf::from),
        provider_policy: motionforge_onnx::ProviderPolicy::required(
            motionforge_onnx::ProviderKind::Cpu,
        ),
        require_runtime: false,
    };
    let model = match OnnxModel::load(&model_path, config) {
        Ok(model) => model,
        Err(error) if std::env::var_os("MOTIONFORGE_REQUIRE_ONNX").is_none() => {
            eprintln!("SKIP: ONNX Runtime prerequisite unavailable: {error}");
            let _ = fs::remove_file(model_path);
            return;
        }
        Err(error) => panic!("MOTIONFORGE_REQUIRE_ONNX=1 requires model-bound builder: {error}"),
    };
    let descriptor = graph_tensor_descriptor();
    let mut graph = RenderGraph::new();
    let mut input_resource = TensorResource::new("input", descriptor.clone());
    input_resource.external = true;
    let input = graph.import_tensor(input_resource).unwrap();
    let invalid = TensorDescriptor {
        alignment: 3,
        ..descriptor.clone()
    };
    let error = model
        .inference()
        .input("input", input)
        .output("output", invalid)
        .attach(&mut graph)
        .unwrap_err();
    assert!(matches!(
        error,
        motionforge_onnx::InferenceBuildError::Graph(
            motionforge_gpu::GraphError::InvalidTensorDescriptor(_)
        )
    ));

    let outputs = model
        .inference()
        .input("input", input)
        .output("output", descriptor)
        .attach(&mut graph)
        .unwrap();
    assert_eq!(outputs.tensor("output").unwrap().index(), 1);
    assert_eq!(outputs.names().collect::<Vec<_>>(), vec!["output"]);
    let plan = graph.finish().unwrap();
    assert_eq!(plan.tensors().len(), 2);
    assert_eq!(plan.passes().len(), 1);
    let _ = fs::remove_file(model_path);
}

#[test]
fn real_cpu_inference_runs_add_relu_when_runtime_is_supplied() {
    let model_path = fixture_path("direct");
    let config = RuntimeConfig::from_env().unwrap();
    let model = match OnnxModel::load(&model_path, config) {
        Ok(model) => model,
        Err(error) if !std::env::var_os("MOTIONFORGE_REQUIRE_ONNX").is_some() => {
            eprintln!("SKIP: ONNX Runtime prerequisite unavailable: {error}");
            let _ = fs::remove_file(model_path);
            return;
        }
        Err(error) => panic!("MOTIONFORGE_REQUIRE_ONNX=1 requires real inference: {error}"),
    };
    let input = Tensor::f32(
        vec![1, 1, 2, 1],
        motionforge_onnx::TensorLayout::NHWC,
        vec![-2.0, 2.0],
    )
    .unwrap();
    let (output, report) = model.run("input", &input).unwrap();
    assert_eq!(report.provider, motionforge_onnx::ProviderKind::Cpu);
    assert_eq!(
        report.decision.actual_placement,
        GraphPlacement::HostStaging
    );
    assert_eq!(report.decision.input_copies, 1);
    assert_eq!(report.decision.output_copies, 1);
    assert!(!report.decision.fell_back);
    assert_eq!(output.f32_values().unwrap(), vec![0.0, 3.0]);
    let _ = fs::remove_file(model_path);
}
