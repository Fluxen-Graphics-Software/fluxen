#![cfg(feature = "coreml")]

use motionforge_onnx::{
    InferenceNode, InferencePlacement, InferenceReport, OnnxModel, ProviderKind, ProviderPolicy,
    RuntimeConfig, Tensor, TensorBinding, TensorLayout,
};
use std::path::PathBuf;

#[test]
fn coreml_is_explicitly_opt_in() {
    let config = RuntimeConfig::default();
    assert_eq!(config.provider_policy, ProviderPolicy::Auto);
    assert!(!config.require_runtime);
}

#[test]
fn coreml_required_policy_does_not_resolve_to_cpu() {
    assert_eq!(
        ProviderPolicy::required(ProviderKind::CoreMl),
        ProviderPolicy::Required(ProviderKind::CoreMl)
    );
}

#[test]
fn coreml_execution_is_host_staged_and_reports_provider() {
    let model_path = deterministic_add_relu_model();
    let config = RuntimeConfig {
        runtime_path: std::env::var_os("MOTIONFORGE_ONNX_RUNTIME").map(PathBuf::from),
        provider_policy: ProviderPolicy::required(ProviderKind::CoreMl),
        require_runtime: std::env::var_os("MOTIONFORGE_REQUIRE_COREML").is_some(),
    };
    let model = match OnnxModel::load(&model_path, config) {
        Ok(model) => model,
        Err(error) if std::env::var_os("MOTIONFORGE_REQUIRE_COREML").is_none() => {
            eprintln!("SKIP: CoreML prerequisite unavailable: {error}");
            let _ = std::fs::remove_file(&model_path);
            return;
        }
        Err(error) => panic!("MOTIONFORGE_REQUIRE_COREML=1 requires CoreML: {error}"),
    };

    let node = InferenceNode::new(
        TensorBinding::new("input", TensorLayout::NHWC).expect("valid input binding"),
    )
    .with_output(TensorBinding::new("output", TensorLayout::NHWC).expect("valid output binding"))
    .with_placement(InferencePlacement::HostStaging)
    .with_provider_policy(ProviderPolicy::required(ProviderKind::CoreMl));
    let input = Tensor::f32(vec![1, 1, 2, 1], TensorLayout::NHWC, vec![-2.0, 2.0])
        .expect("valid input tensor");
    let (_output, report): (_, InferenceReport) = node
        .run(&model, &input)
        .expect("CoreML must execute after strict load succeeds");

    assert_eq!(report.provider, ProviderKind::CoreMl);
    assert_eq!(report.placement, InferencePlacement::HostStaging);
    let expected_input_materialization = if input
        .bytes()
        .as_ptr()
        .align_offset(std::mem::align_of::<f32>())
        == 0
    {
        0
    } else {
        input.byte_len()
    };
    assert_eq!(report.transfer.input_bytes, expected_input_materialization);
    assert_eq!(report.decision.input_copies, 1);
    assert_eq!(report.decision.output_copies, 1);
    assert!(!report.decision.fell_back);
    assert_eq!(report.decision.actual_provider, ProviderKind::CoreMl);
    let _ = std::fs::remove_file(model_path);
}

fn deterministic_add_relu_model() -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "motionforge-coreml-add-relu-{}.onnx",
        std::process::id()
    ));
    std::fs::write(&path, add_relu_model_bytes()).expect("write deterministic ONNX fixture");
    path
}

fn add_relu_model_bytes() -> Vec<u8> {
    fn varint(mut value: u64, output: &mut Vec<u8>) {
        while value >= 0x80 {
            output.push((value as u8) | 0x80);
            value >>= 7;
        }
        output.push(value as u8);
    }
    fn field_varint(field: u32, value: u64, output: &mut Vec<u8>) {
        varint(u64::from(field << 3), output);
        varint(value, output);
    }
    fn field_bytes(field: u32, value: &[u8], output: &mut Vec<u8>) {
        varint(u64::from((field << 3) | 2), output);
        varint(value.len() as u64, output);
        output.extend_from_slice(value);
    }
    let mut graph = Vec::new();
    let mut add_node = Vec::new();
    field_bytes(1, b"input", &mut add_node);
    field_bytes(1, b"bias", &mut add_node);
    field_bytes(2, b"sum", &mut add_node);
    field_bytes(3, b"add", &mut add_node);
    field_bytes(4, b"Add", &mut add_node);
    field_bytes(1, &add_node, &mut graph);
    let mut relu_node = Vec::new();
    field_bytes(1, b"sum", &mut relu_node);
    field_bytes(2, b"output", &mut relu_node);
    field_bytes(3, b"relu", &mut relu_node);
    field_bytes(4, b"Relu", &mut relu_node);
    field_bytes(1, &relu_node, &mut graph);
    let mut tensor_shape = Vec::new();
    for dimension_value in [1_u64, 1, 2, 1] {
        let mut dimension_message = Vec::new();
        field_varint(1, dimension_value, &mut dimension_message);
        field_bytes(1, &dimension_message, &mut tensor_shape);
    }
    let mut tensor_type = Vec::new();
    field_varint(1, 1, &mut tensor_type);
    field_bytes(2, &tensor_shape, &mut tensor_type);
    let mut type_proto = Vec::new();
    field_bytes(1, &tensor_type, &mut type_proto);
    let value_info = |name: &[u8]| {
        let mut value = Vec::new();
        field_bytes(1, name, &mut value);
        field_bytes(2, &type_proto, &mut value);
        value
    };
    field_bytes(11, &value_info(b"input"), &mut graph);
    field_bytes(12, &value_info(b"output"), &mut graph);
    let mut initializer = Vec::new();
    field_varint(1, 1, &mut initializer);
    field_varint(2, 1, &mut initializer);
    field_bytes(8, b"bias", &mut initializer);
    initializer.extend_from_slice(&[0x22, 0x04, 0x00, 0x00, 0x80, 0x3f]);
    field_bytes(5, &initializer, &mut graph);
    let mut opset = Vec::new();
    field_varint(2, 13, &mut opset);
    let mut model = Vec::new();
    field_varint(1, 8, &mut model);
    field_bytes(7, &graph, &mut model);
    field_bytes(8, &opset, &mut model);
    model
}
