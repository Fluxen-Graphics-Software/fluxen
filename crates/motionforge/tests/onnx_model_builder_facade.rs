#![cfg(feature = "onnx")]

use motionforge::graph::{
    HostTensorPayload, Pass, ProviderKind, ProviderPolicy, RenderGraph, TensorDescriptor,
    TensorMemory, TensorShape,
};
use motionforge::inference::{OnnxExternalExecutor, OnnxModel, RuntimeConfig};
use motionforge::{ScalarType, TensorLayout};
use std::{fs, path::PathBuf};

fn fixture_path() -> PathBuf {
    let directory =
        std::env::temp_dir().join(format!("motionforge-onnx-facade-{}", std::process::id()));
    fs::create_dir_all(&directory).expect("create fixture directory");
    let path = directory.join("add-relu.onnx");
    fs::write(&path, add_relu_model()).expect("write deterministic ONNX fixture");
    path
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
        let mut dimension_proto = Vec::new();
        field_varint(1, *dimension, &mut dimension_proto);
        field_bytes(1, &dimension_proto, &mut output);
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

fn add_relu_model() -> Vec<u8> {
    let mut initializer = Vec::new();
    field_varint(1, 1, &mut initializer);
    field_varint(2, 1, &mut initializer);
    string_field(8, "bias", &mut initializer);
    initializer.extend_from_slice(&[0x22, 0x04, 0x00, 0x00, 0x80, 0x3f]);

    let mut graph = Vec::new();
    field_bytes(
        1,
        &node(&["input", "bias"], "sum", "add", "Add"),
        &mut graph,
    );
    field_bytes(1, &node(&["sum"], "output", "relu", "Relu"), &mut graph);
    string_field(2, "add_relu_rgba32f", &mut graph);
    field_bytes(5, &initializer, &mut graph);
    field_bytes(11, &value_info("input", &[1, 1, 1, 4]), &mut graph);
    field_bytes(12, &value_info("output", &[1, 1, 1, 4]), &mut graph);
    field_bytes(12, &value_info("sum", &[1, 1, 1, 4]), &mut graph);

    let mut opset = Vec::new();
    field_varint(2, 13, &mut opset);
    let mut model = Vec::new();
    field_varint(1, 8, &mut model);
    field_bytes(7, &graph, &mut model);
    field_bytes(8, &opset, &mut model);
    model
}

#[test]
fn model_bound_graph_builder_executes_through_the_public_host_adapter() {
    let model_path = fixture_path();
    let fixture_directory = model_path.parent().unwrap().to_path_buf();
    let model = match OnnxModel::load(&model_path, RuntimeConfig::from_env().unwrap()) {
        Ok(model) => model,
        Err(error) if std::env::var_os("MOTIONFORGE_REQUIRE_ONNX").is_none() => {
            eprintln!("SKIP: ONNX Runtime prerequisite unavailable: {error}");
            let _ = fs::remove_file(&model_path);
            let _ = fs::remove_dir(&fixture_directory);
            return;
        }
        Err(error) => panic!("MOTIONFORGE_REQUIRE_ONNX=1 requires ONNX Runtime: {error}"),
    };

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
        .import_tensor(motionforge::graph::TensorResource::new(
            "input",
            descriptor.clone(),
        ))
        .unwrap();
    let outputs = model
        .inference()
        .input("input", input)
        .output("output", descriptor.clone())
        .output("sum", descriptor.clone())
        .provider(ProviderPolicy::required(ProviderKind::Cpu))
        .attach(&mut graph)
        .unwrap();
    let output = outputs.tensor("output").unwrap();
    let sum = outputs.tensor("sum").unwrap();
    let plan = graph.finish().unwrap();
    let pass = match &plan.passes()[0] {
        Pass::ExternalInference(pass) => pass,
        other => panic!("expected model-bound external operation, got {other:?}"),
    };
    let input_bytes = [-2.0_f32, 2.0, 3.0, -4.0]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect::<Vec<_>>();
    let payload = HostTensorPayload::new(input, descriptor, input_bytes.clone()).unwrap();
    let mut executor = OnnxExternalExecutor::for_graph(model).unwrap();
    let (payloads, report) = executor
        .execute_host_staged_with_report(pass, &[payload])
        .unwrap();

    let expected_output = [0.0_f32, 3.0, 4.0, 0.0]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect::<Vec<_>>();
    let expected_sum = [-1.0_f32, 3.0, 4.0, -3.0]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect::<Vec<_>>();
    assert_eq!(payloads.len(), 2);
    assert_eq!(
        payloads
            .iter()
            .find(|payload| payload.tensor() == output)
            .unwrap()
            .bytes(),
        expected_output
    );
    assert_eq!(
        payloads
            .iter()
            .find(|payload| payload.tensor() == sum)
            .unwrap()
            .bytes(),
        expected_sum
    );
    assert_eq!(report.provider, ProviderKind::Cpu);
    assert_eq!(report.decision.actual_provider, ProviderKind::Cpu);
    assert_eq!(report.decision.input_copies, 1);
    assert_eq!(report.decision.output_copies, 2);
    assert!(!report.decision.fell_back);
    let expected_materialized_input_bytes = if input_bytes
        .as_ptr()
        .align_offset(std::mem::align_of::<f32>())
        == 0
    {
        0
    } else {
        input_bytes.len()
    };
    assert_eq!(
        report.transfer.input_bytes,
        expected_materialized_input_bytes
    );
    assert_eq!(
        report.transfer.output_bytes,
        expected_output.len() + expected_sum.len()
    );

    let _ = fs::remove_file(&model_path);
    let _ = fs::remove_dir(&fixture_directory);
}
