//! RED facade contract for the future zero-copy ONNX surface.

use motionforge::{
    BackendApi, DeviceIdentity, ExternalMemoryKind, ExternalProviderCapabilities,
    InferencePlacement, IoBindingCapabilities, MemoryAccess, ProviderKind, ProviderPolicy,
    ScalarType, SyncMechanism, TensorInteropCapabilities, ZeroCopyRequest, ZeroCopyStrictness,
};
#[test]
fn facade_exposes_zero_copy_without_exposing_provider_handles() {
    let device = DeviceIdentity {
        api: BackendApi::Wgpu,
        adapter: [1; 32],
        device: [2; 32],
        driver: [3; 32],
    };
    let capabilities = ExternalProviderCapabilities {
        provider: ProviderKind::WebGpu,
        device,
        memory: vec![ExternalMemoryKind::WgpuBuffer],
        synchronization: vec![SyncMechanism::Timeline],
        io_binding: IoBindingCapabilities {
            inputs: true,
            outputs: true,
            aliases: false,
        },
        tensors: TensorInteropCapabilities {
            scalar_types: vec![ScalarType::F32],
            layouts: vec![motionforge::TensorLayout::NHWC],
            supports_strides: false,
        },
        capability_revision: [4; 32],
    };
    let request = ZeroCopyRequest {
        provider: ProviderPolicy::required(ProviderKind::WebGpu),
        device,
        strictness: ZeroCopyStrictness::Required,
        input_bindings: vec![],
        output_bindings: vec![],
    };

    let plan = request.negotiate(&capabilities).unwrap();
    assert_eq!(plan.actual_placement(), InferencePlacement::DeviceInterop);
    assert_eq!(plan.memory_access(), MemoryAccess::ReadWrite);
}
