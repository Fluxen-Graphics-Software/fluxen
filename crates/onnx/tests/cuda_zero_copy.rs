use motionforge_core::{ScalarType, TensorLayout};
use motionforge_gpu::{
    BackendApi, DeviceIdentity, ExternalAllocationId, ExternalMemoryKind, ExternalMemoryLease,
    ExternalProviderCapabilities, IoBindingCapabilities, IoBindingPlan, MemoryAccess, MemoryOwner,
    ProviderKind, SyncMechanism, SyncProducer, SynchronizationToken, TensorDescriptor,
    TensorInteropCapabilities, TensorMemory, TensorShape, ZeroCopyError,
};
use motionforge_onnx::{CudaZeroCopyCertificate, CudaZeroCopyError, CudaZeroCopyRuntime};

fn cuda_device(seed: u8) -> DeviceIdentity {
    DeviceIdentity {
        api: BackendApi::Cuda,
        adapter: [seed; 32],
        device: [seed.wrapping_add(1); 32],
        driver: [seed.wrapping_add(2); 32],
    }
}

fn descriptor() -> TensorDescriptor {
    TensorDescriptor {
        scalar: ScalarType::F32,
        shape: TensorShape::Static(vec![1, 1, 1, 4]),
        layout: TensorLayout::NHWC,
        strides: vec![16, 16, 16, 4],
        alignment: 4,
        memory: TensorMemory::SharedExternal,
    }
}

fn binding(
    name: &str,
    tensor: u32,
    allocation: ExternalAllocationId,
    device: DeviceIdentity,
    complete: bool,
) -> IoBindingPlan {
    let ready =
        SynchronizationToken::new(SyncProducer::Backend, device, 7, SyncMechanism::CudaEvent);
    let mut lease = ExternalMemoryLease::new(
        allocation,
        MemoryOwner::Shared,
        device,
        MemoryAccess::ReadWrite,
        ready,
    )
    .expect("fixture lease must be valid");
    if complete {
        lease
            .complete(SynchronizationToken::new(
                SyncProducer::Provider,
                device,
                8,
                SyncMechanism::CudaEvent,
            ))
            .expect("fixture provider completion must be valid");
    }
    IoBindingPlan::new(
        name,
        motionforge_gpu::TensorId::from_raw(tensor),
        descriptor(),
        allocation,
        if name == "input" {
            MemoryAccess::Read
        } else {
            MemoryAccess::Write
        },
    )
    .expect("fixture binding must be valid")
    .with_lease(lease)
    .expect("fixture lease must match binding")
}

fn capabilities(device: DeviceIdentity) -> ExternalProviderCapabilities {
    ExternalProviderCapabilities {
        provider: ProviderKind::Cuda,
        device,
        memory: vec![ExternalMemoryKind::CudaBuffer],
        synchronization: vec![SyncMechanism::CudaEvent],
        io_binding: IoBindingCapabilities {
            inputs: true,
            outputs: true,
            aliases: true,
        },
        tensors: TensorInteropCapabilities {
            scalar_types: vec![ScalarType::F32],
            layouts: vec![TensorLayout::NHWC],
            supports_strides: false,
        },
        capability_revision: [11; 32],
    }
}

#[test]
fn cuda_certificate_preserves_provider_allocations_and_reports_no_host_copies() {
    let device = cuda_device(1);
    let certificate = CudaZeroCopyCertificate::issue(
        CudaZeroCopyRuntime::contract("ort-cuda-interop-test-v1"),
        capabilities(device),
        device,
        vec![binding("input", 1, ExternalAllocationId(41), device, true)],
        vec![binding("output", 2, ExternalAllocationId(42), device, true)],
    )
    .expect("complete CUDA interop evidence must certify");

    assert_eq!(certificate.provider(), ProviderKind::Cuda);
    assert_eq!(certificate.device(), device);
    assert_eq!(certificate.input_allocations(), &[ExternalAllocationId(41)]);
    assert_eq!(
        certificate.output_allocations(),
        &[ExternalAllocationId(42)]
    );
    assert_eq!(certificate.report().input_copies(), 0);
    assert_eq!(certificate.report().output_copies(), 0);
    assert_eq!(certificate.report().host_copy_count(), 0);
}

#[test]
fn cuda_certificate_rejects_missing_provider_completion_before_retirement() {
    let device = cuda_device(2);
    let error = CudaZeroCopyCertificate::issue(
        CudaZeroCopyRuntime::contract("ort-cuda-interop-test-v1"),
        capabilities(device),
        device,
        vec![binding("input", 1, ExternalAllocationId(51), device, false)],
        vec![binding("output", 2, ExternalAllocationId(52), device, true)],
    )
    .expect_err("provider completion is required before zero-copy certification");

    assert!(matches!(
        error,
        CudaZeroCopyError::ProviderCompletionMissing {
            allocation: ExternalAllocationId(51)
        }
    ));
}

#[test]
fn cuda_certificate_rejects_wgpu_allocation_identity() {
    let cuda_device = cuda_device(3);
    let wgpu_device = DeviceIdentity {
        api: BackendApi::Wgpu,
        ..cuda_device
    };
    let error = CudaZeroCopyCertificate::issue(
        CudaZeroCopyRuntime::contract("ort-cuda-interop-test-v1"),
        capabilities(cuda_device),
        wgpu_device,
        vec![binding(
            "input",
            1,
            ExternalAllocationId(61),
            wgpu_device,
            true,
        )],
        vec![binding(
            "output",
            2,
            ExternalAllocationId(62),
            wgpu_device,
            true,
        )],
    )
    .expect_err("CUDA certificate must not accept wgpu physical resources");

    assert!(matches!(
        error,
        CudaZeroCopyError::BackendApiMismatch { .. }
    ));
}

#[test]
fn cuda_zero_copy_runtime_obeys_strict_environment_policy() {
    let strict = matches!(
        std::env::var("MOTIONFORGE_REQUIRE_ZERO_COPY")
            .ok()
            .as_deref(),
        Some("1") | Some("true") | Some("TRUE")
    );

    match CudaZeroCopyRuntime::from_environment() {
        Ok(Some(runtime)) => assert!(!runtime.runtime_abi().is_empty()),
        Ok(None) => {
            assert!(
                !strict,
                "strict zero-copy mode must fail when CUDA is absent"
            );
            eprintln!("SKIP: CUDA zero-copy runtime is unavailable");
        }
        Err(error) => {
            assert!(
                strict,
                "non-strict runs must report an explicit skip instead of failing"
            );
            assert!(matches!(
                error,
                CudaZeroCopyError::RuntimeUnavailable { .. } | CudaZeroCopyError::FeatureDisabled
            ));
        }
    }
}

#[test]
fn cuda_zero_copy_error_preserves_typed_interop_source() {
    let error = CudaZeroCopyError::from(ZeroCopyError::EmptyBindings);
    let source = std::error::Error::source(&error).expect("interop source must be preserved");

    assert!(source.is::<ZeroCopyError>());
    assert!(error.to_string().contains("interop validation failed"));
}
