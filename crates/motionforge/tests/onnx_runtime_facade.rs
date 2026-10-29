#![cfg(feature = "onnx")]

use motionforge::inference::{
    InferenceNode, OnnxExternalExecutor, ProviderKind, TensorBinding, TensorLayout,
};

#[test]
fn inference_facade_exposes_host_staged_executor_contract() {
    let node = InferenceNode::new(TensorBinding::new("input", TensorLayout::NHWC).unwrap());
    let capabilities = OnnxExternalExecutor::cpu_capabilities();

    assert_eq!(node.input().name(), "input");
    assert_eq!(capabilities.provider, ProviderKind::Cpu);
    assert!(!capabilities.io_binding.inputs);
    assert!(!capabilities.io_binding.outputs);
}
