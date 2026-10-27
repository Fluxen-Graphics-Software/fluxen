#![cfg(feature = "onnx")]

use motionforge::inference::{ProviderKind, ProviderPolicy, Tensor, TensorLayout};

#[test]
fn public_facade_exposes_onnx_contracts_without_runtime_types() {
    let tensor = Tensor::f32(vec![1, 2, 2, 1], TensorLayout::NHWC, vec![0.0; 4]).unwrap();
    assert_eq!(tensor.byte_len(), 16);
    assert_eq!(ProviderPolicy::default(), ProviderPolicy::Auto);
}

#[test]
fn public_facade_uses_the_neutral_provider_vocabulary() {
    assert_eq!(
        ProviderPolicy::required(ProviderKind::Cuda),
        ProviderPolicy::Required(ProviderKind::Cuda)
    );
}
