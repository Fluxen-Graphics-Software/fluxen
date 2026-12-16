use motionforge_core::TensorLayout as CoreTensorLayout;
use motionforge_gpu::{
    ExternalInferencePass, ExternalTensorBinding, HostTensorPayload,
    InferencePlacement as GraphPlacement, Pass, ProviderKind as GraphProvider,
    ProviderPolicy as GraphProviderPolicy, RenderGraph, TensorDescriptor, TensorMemory,
    TensorResource, TensorShape,
};
use motionforge_onnx::{
    InferenceError, InferenceNode, InferencePlacement as OnnxPlacement, ModelDescriptor,
    OnnxExternalExecutor, OnnxModel, ProviderCapabilities, RuntimeConfig, Tensor, TensorBinding,
};
use std::{fs, path::PathBuf};

fn fixture_path(label: &str) -> PathBuf {
    fixture_path_with_bias(label, 1.0)
}

fn fixture_path_with_bias(label: &str, bias: f32) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "motionforge-add-relu-{}-{}.onnx",
        label,
        std::process::id()
    ));
    let model = add_relu_model_with_bias(bias);
    fs::write(&path, model).expect("write deterministic ONNX fixture");
    path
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

fn initializer(bias: f32) -> Vec<u8> {
    let mut value = Vec::new();
    field_varint(1, 1, &mut value);
    field_varint(2, 1, &mut value);
    string_field(8, "bias", &mut value);
    field_bytes(4, &bias.to_le_bytes(), &mut value);
    value
}

fn add_relu_model_with_bias(bias: f32) -> Vec<u8> {
    let mut graph = Vec::new();
    field_bytes(
        1,
        &node(&["input", "bias"], "sum", "add", "Add"),
        &mut graph,
    );
    field_bytes(1, &node(&["sum"], "output", "relu", "Relu"), &mut graph);
    string_field(2, "add_relu", &mut graph);
    field_bytes(5, &initializer(bias), &mut graph);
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
fn real_models_share_one_runtime_and_keep_independent_sessions() {
    let discovered = RuntimeConfig::from_env().unwrap();
    let runtime_path = match discovered.runtime_path {
        Some(path) => path,
        None if !discovered.require_runtime => {
            eprintln!("SKIP: explicit ONNX Runtime library required for runtime identity test");
            return;
        }
        None => panic!("MOTIONFORGE_REQUIRE_ONNX=1 requires an explicit ONNX Runtime library"),
    };
    let canonical = fs::canonicalize(&runtime_path).expect("configured runtime must exist");
    let config = |runtime_path| RuntimeConfig {
        runtime_path,
        provider_policy: GraphProviderPolicy::required(GraphProvider::Cpu),
        require_runtime: discovered.require_runtime,
    };
    let first_path = fixture_path("reuse-first");
    let second_path = fixture_path_with_bias("reuse-second", 3.0);
    let invalid_model = fixture_path("reuse-corrupt");
    fs::write(&invalid_model, [0xff]).unwrap();

    assert!(matches!(
        OnnxModel::load(
            &first_path,
            config(Some(first_path.with_extension("missing")))
        ),
        Err(InferenceError::RuntimeUnavailable { .. })
    ));
    let first = OnnxModel::load(&first_path, config(Some(runtime_path))).unwrap();
    assert!(matches!(
        OnnxModel::load(&invalid_model, config(Some(canonical.clone()))),
        Err(InferenceError::Runtime { .. })
    ));
    assert!(matches!(
        OnnxModel::load(&first_path, config(Some(second_path.clone()))),
        Err(InferenceError::RuntimeLibraryConflict { .. })
    ));
    let second = OnnxModel::load(&second_path, config(Some(canonical))).unwrap();
    assert_ne!(
        first.descriptor().model_hash(),
        second.descriptor().model_hash()
    );

    let input = Tensor::f32(
        vec![1, 1, 2, 1],
        motionforge_onnx::TensorLayout::NHWC,
        vec![-2.0, 2.0],
    )
    .unwrap();
    let (actual, _) = first.run("input", &input).unwrap();
    assert_eq!(actual.f32_values().unwrap(), &[0.0, 3.0]);
    let (actual, _) = second.run("input", &input).unwrap();
    assert_eq!(actual.f32_values().unwrap(), &[1.0, 5.0]);
    drop((first, second));

    let next = OnnxModel::load(&first_path, config(None)).unwrap();
    let (actual, _) = next.run("input", &input).unwrap();
    assert_eq!(actual.f32_values().unwrap(), &[0.0, 3.0]);
    for path in [first_path, second_path, invalid_model] {
        fs::remove_file(path).unwrap();
    }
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
fn direct_node_borrows_matching_f32_input_and_materializes_only_layout_conversion() {
    let model_path = fixture_path("direct-input-borrow");
    let config = RuntimeConfig::from_env().unwrap();
    let model = match OnnxModel::load(&model_path, config) {
        Ok(model) => model,
        Err(error) if std::env::var_os("MOTIONFORGE_REQUIRE_ONNX").is_none() => {
            eprintln!("SKIP: ONNX Runtime prerequisite unavailable: {error}");
            let _ = fs::remove_file(model_path);
            return;
        }
        Err(error) => panic!("MOTIONFORGE_REQUIRE_ONNX=1 requires direct inference: {error}"),
    };
    let node = InferenceNode::new(
        TensorBinding::new("input", motionforge_onnx::TensorLayout::NHWC).unwrap(),
    )
    .with_output(TensorBinding::new("output", motionforge_onnx::TensorLayout::NHWC).unwrap());

    let matching = Tensor::f32(
        vec![1, 1, 2, 1],
        motionforge_onnx::TensorLayout::NHWC,
        vec![-2.0, 2.0],
    )
    .unwrap();
    let (matching_output, matching_report) = node.run(&model, &matching).unwrap();
    assert_eq!(matching_output.f32_values().unwrap(), vec![0.0, 3.0]);
    assert_eq!(matching_report.transfer.input_bytes, 0);
    assert_eq!(matching_report.decision.input_copies, 1);
    assert_eq!(matching_report.placement, OnnxPlacement::HostStaging);
    let _ = fs::remove_file(model_path);
}

#[test]
fn direct_node_materializes_differing_f32_layout_without_changing_values() {
    let model_path = fixture_path("direct-layout-conversion");
    let config = RuntimeConfig::from_env().unwrap();
    let model = match OnnxModel::load(&model_path, config) {
        Ok(model) => model,
        Err(error) if std::env::var_os("MOTIONFORGE_REQUIRE_ONNX").is_none() => {
            eprintln!("SKIP: ONNX Runtime prerequisite unavailable: {error}");
            let _ = fs::remove_file(model_path);
            return;
        }
        Err(error) => panic!("MOTIONFORGE_REQUIRE_ONNX=1 requires direct inference: {error}"),
    };
    let node = InferenceNode::new(
        TensorBinding::new("input", motionforge_core::TensorLayout::NHWC).unwrap(),
    )
    .with_output(TensorBinding::new("output", motionforge_core::TensorLayout::NHWC).unwrap());
    let converted = Tensor::f32(
        vec![1, 1, 1, 2],
        motionforge_core::TensorLayout::NCHW,
        vec![-2.0, 2.0],
    )
    .unwrap();
    let (converted_output, converted_report) = node.run(&model, &converted).unwrap();
    assert_eq!(converted_output.f32_values().unwrap(), vec![0.0, 3.0]);
    assert_eq!(converted_output.shape(), &[1, 1, 2, 1]);
    assert_eq!(converted_report.transfer.input_bytes, converted.byte_len());
    assert_eq!(converted_report.decision.input_copies, 1);
    assert_eq!(converted_report.placement, OnnxPlacement::HostStaging);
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
    let inference_pass = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            Pass::ExternalInference(pass) => Some(pass),
            _ => None,
        })
        .expect("legacy graph contains its ONNX operation");
    let mut executor = OnnxExternalExecutor::new(model, node).unwrap();
    let (outputs, report) = executor
        .execute_host_staged_with_report(inference_pass, std::slice::from_ref(&payload))
        .unwrap();
    assert_eq!(
        report.transfer.input_bytes, 0,
        "aligned legacy graph input must be borrowed without a full-payload temporary"
    );
    assert_eq!(report.transfer.output_bytes, 8);
    assert_eq!(report.decision.input_copies, 1);
    assert_eq!(report.decision.output_copies, 1);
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
