//! Optional ONNX inference for MotionForge-owned tensors.
//!
//! The crate deliberately keeps `ort` private. Applications should use the re-exported
//! MotionForge types through the `motionforge::inference` facade module.

mod inference;
mod tensor;

pub use inference::{
    CompiledInferencePlan, CudaZeroCopyCertificate, CudaZeroCopyError, CudaZeroCopyRuntime,
    ExecutionDecision, InferenceBuildError, InferenceError, InferenceGraphNode, InferenceNode,
    InferenceOpBuilder, InferenceOutputs, InferencePlacement, InferencePlanCache, InferencePlanKey,
    InferenceReport, ModelDescriptor, ModelHash, OnnxExternalExecutor, OnnxModel,
    OutputLookupError, ProviderCapabilities, ProviderKind, ProviderPolicy, RUNTIME_ABI,
    RuntimeConfig, TensorBinding, TransferMetrics,
};
pub use tensor::{Tensor, TensorError, TensorLayout};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_conversion_contract_is_explicit() {
        let tensor = Tensor::f32(
            vec![1, 2, 2, 3],
            TensorLayout::NCHW,
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
        )
        .unwrap();
        let converted = tensor.to_layout(TensorLayout::NHWC).unwrap();
        assert_eq!(converted.shape(), &[1, 2, 3, 2]);
        assert_eq!(
            converted.f32_values().unwrap(),
            &[
                1.0, 7.0, 2.0, 8.0, 3.0, 9.0, 4.0, 10.0, 5.0, 11.0, 6.0, 12.0
            ]
        );
    }

    #[test]
    fn provider_policy_never_hides_required_failures() {
        assert!(matches!(
            crate::inference::resolve_provider(
                &ProviderPolicy::required(ProviderKind::Cuda),
                &[ProviderKind::Cpu]
            ),
            Err(InferenceError::RequiredProviderUnavailable { .. })
        ));
        assert_eq!(
            crate::inference::resolve_provider(
                &ProviderPolicy::preferred(vec![ProviderKind::Cuda, ProviderKind::Cpu]),
                &[ProviderKind::Cpu]
            )
            .unwrap(),
            ProviderKind::Cpu
        );
    }

    #[test]
    fn model_hash_is_stable_and_descriptors_are_owned() {
        let descriptor = ModelDescriptor::from_bytes("segmentation", b"model");
        assert_eq!(descriptor.model_hash(), ModelHash::from_bytes(b"model"));
        assert_eq!(descriptor.name(), "segmentation");
    }

    #[test]
    fn three_dimensional_layout_conversion_preserves_values() {
        let tensor = Tensor::f32(
            vec![2, 2, 2],
            TensorLayout::CHW,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        )
        .unwrap();
        let converted = tensor.to_layout(TensorLayout::HWC).unwrap();
        assert_eq!(converted.shape(), &[2, 2, 2]);
        assert_eq!(
            converted.f32_values().unwrap(),
            &[1.0, 5.0, 2.0, 6.0, 3.0, 7.0, 4.0, 8.0]
        );
    }

    #[test]
    fn tensor_rejects_invalid_rank_and_element_count() {
        assert!(matches!(
            Tensor::f32(vec![2, 2], TensorLayout::NCHW, vec![0.0; 4]),
            Err(TensorError::RankMismatch { .. })
        ));
        assert!(matches!(
            Tensor::f32(vec![1, 2, 2, 1], TensorLayout::NHWC, vec![0.0; 3]),
            Err(TensorError::ElementCountMismatch { .. })
        ));
    }
}
