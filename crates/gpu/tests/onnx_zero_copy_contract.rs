//! Contract tests for ONNX zero-copy negotiation hardening.

use motionforge_core::{ScalarType, TensorLayout};
use motionforge_gpu::{
    BackendApi, DeviceIdentity, ExternalAllocationId, ExternalMemoryKind,
    ExternalProviderCapabilities, InferencePlacement, IoBindingCapabilities, IoBindingPlan,
    MemoryAccess, MemoryOwner, ProviderKind, ProviderPolicy, RenderGraph, SyncMechanism,
    SyncProducer, SynchronizationToken, TensorDescriptor, TensorInteropCapabilities, TensorMemory,
    TensorResource, TensorShape, ZeroCopyError, ZeroCopyExecutionReport, ZeroCopyRequest,
    ZeroCopyStrictness,
};
fn device(seed: u8) -> DeviceIdentity {
    DeviceIdentity {
        api: BackendApi::Wgpu,
        adapter: [seed; 32],
        device: [seed.wrapping_add(1); 32],
        driver: [seed.wrapping_add(2); 32],
    }
}

fn descriptor(memory: TensorMemory) -> TensorDescriptor {
    TensorDescriptor {
        scalar: ScalarType::F32,
        shape: TensorShape::Static(vec![1, 1, 1, 4]),
        layout: TensorLayout::NHWC,
        strides: vec![16, 16, 16, 4],
        alignment: 4,
        memory,
    }
}

fn capabilities(device: DeviceIdentity) -> ExternalProviderCapabilities {
    ExternalProviderCapabilities {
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
            layouts: vec![TensorLayout::NHWC],
            supports_strides: false,
        },
        capability_revision: [9; 32],
    }
}

fn request(device: DeviceIdentity, strictness: ZeroCopyStrictness) -> ZeroCopyRequest {
    ZeroCopyRequest {
        provider: ProviderPolicy::required(ProviderKind::WebGpu),
        device,
        strictness,
        input_bindings: vec![],
        output_bindings: vec![],
    }
}

fn ready_lease(
    allocation: ExternalAllocationId,
    device: DeviceIdentity,
) -> motionforge_gpu::ExternalMemoryLease {
    motionforge_gpu::ExternalMemoryLease::new(
        allocation,
        MemoryOwner::MotionForge,
        device,
        MemoryAccess::ReadWrite,
        SynchronizationToken::new(SyncProducer::Backend, device, 1, SyncMechanism::Timeline),
    )
    .expect("fixture lease must be valid")
}

fn bound_input(
    name: &str,
    allocation: ExternalAllocationId,
    device: DeviceIdentity,
) -> IoBindingPlan {
    IoBindingPlan::new(
        name,
        motionforge_gpu::TensorId::from_raw(1),
        descriptor(TensorMemory::SharedExternal),
        allocation,
        MemoryAccess::Read,
    )
    .expect("fixture binding must be valid")
    .with_lease(ready_lease(allocation, device))
    .expect("fixture lease must match binding")
}

fn complete_request(device: DeviceIdentity) -> ZeroCopyRequest {
    let input = bound_input("input", ExternalAllocationId(1), device);
    let output = IoBindingPlan::new(
        "output",
        motionforge_gpu::TensorId::from_raw(2),
        descriptor(TensorMemory::SharedExternal),
        ExternalAllocationId(2),
        MemoryAccess::Write,
    )
    .expect("fixture output must be valid")
    .with_lease(ready_lease(ExternalAllocationId(2), device))
    .expect("fixture lease must match output");
    ZeroCopyRequest {
        provider: ProviderPolicy::required(ProviderKind::WebGpu),
        device,
        strictness: ZeroCopyStrictness::Required,
        input_bindings: vec![input],
        output_bindings: vec![output],
    }
}

#[test]
fn empty_bindings_are_invalid_even_when_host_staging_is_preferred() {
    let request = request(device(1), ZeroCopyStrictness::Preferred);

    assert!(matches!(
        request.negotiate(&capabilities(device(1))),
        Err(ZeroCopyError::EmptyBindings)
    ));
}

#[test]
fn binding_without_allocation_identity_is_rejected() {
    let result = IoBindingPlan::new(
        "input",
        motionforge_gpu::TensorId::from_raw(1),
        descriptor(TensorMemory::SharedExternal),
        ExternalAllocationId(0),
        MemoryAccess::Read,
    );

    assert!(matches!(
        result,
        Err(ZeroCopyError::MissingAllocationIdentity { .. })
    ));
}

#[test]
fn binding_without_lifetime_lease_cannot_negotiate_device_interop() {
    let binding = IoBindingPlan::new(
        "input",
        motionforge_gpu::TensorId::from_raw(1),
        descriptor(TensorMemory::SharedExternal),
        ExternalAllocationId(1),
        MemoryAccess::Read,
    )
    .unwrap();
    let request = ZeroCopyRequest {
        provider: ProviderPolicy::required(ProviderKind::WebGpu),
        device: device(1),
        strictness: ZeroCopyStrictness::Required,
        input_bindings: vec![binding.clone()],
        output_bindings: vec![binding],
    };

    assert!(matches!(
        request.negotiate(&capabilities(device(1))),
        Err(ZeroCopyError::MissingLease { .. })
    ));
}

#[test]
fn preferred_missing_lease_reports_host_staging_fallback() {
    let binding = IoBindingPlan::new(
        "input",
        motionforge_gpu::TensorId::from_raw(1),
        descriptor(TensorMemory::SharedExternal),
        ExternalAllocationId(1),
        MemoryAccess::Read,
    )
    .unwrap();
    let request = ZeroCopyRequest {
        provider: ProviderPolicy::required(ProviderKind::WebGpu),
        device: device(1),
        strictness: ZeroCopyStrictness::Preferred,
        input_bindings: vec![binding.clone()],
        output_bindings: vec![binding],
    };

    let plan = request
        .negotiate(&capabilities(device(1)))
        .expect("preferred policy must preserve host staging fallback");
    assert_eq!(plan.actual_placement(), InferencePlacement::HostStaging);
    assert!(plan.fell_back());
}

#[test]
fn missing_provider_backend_synchronization_cannot_negotiate_device_interop() {
    let request = complete_request(device(1));
    let mut capabilities = capabilities(device(1));
    capabilities.synchronization.clear();

    assert!(matches!(
        request.negotiate(&capabilities),
        Err(ZeroCopyError::CapabilityMissing { .. })
    ));
}

#[test]
fn complete_binding_evidence_is_required_for_device_interop() {
    let request = complete_request(device(1));

    let plan = request
        .negotiate(&capabilities(device(1)))
        .expect("complete binding evidence should negotiate");
    assert_eq!(plan.actual_placement(), InferencePlacement::DeviceInterop);
}

#[test]
fn mismatched_lease_allocation_is_typed_failure() {
    let binding = IoBindingPlan::new(
        "input",
        motionforge_gpu::TensorId::from_raw(1),
        descriptor(TensorMemory::SharedExternal),
        ExternalAllocationId(1),
        MemoryAccess::Read,
    )
    .unwrap();

    assert!(matches!(
        binding.with_lease(ready_lease(ExternalAllocationId(2), device(1))),
        Err(ZeroCopyError::AllocationMismatch { .. })
    ));
}

#[test]
fn unleased_bindings_cannot_claim_zero_copy_in_execution_report() {
    let binding = IoBindingPlan::new(
        "input",
        motionforge_gpu::TensorId::from_raw(1),
        descriptor(TensorMemory::SharedExternal),
        ExternalAllocationId(1),
        MemoryAccess::Read,
    )
    .unwrap();

    assert!(matches!(
        ZeroCopyExecutionReport::from_bindings(
            ProviderKind::WebGpu,
            InferencePlacement::DeviceInterop,
            vec![binding],
        ),
        Err(ZeroCopyError::MissingLease { .. })
    ));
}

#[test]
fn empty_execution_report_cannot_claim_zero_copy() {
    assert!(matches!(
        ZeroCopyExecutionReport::from_bindings(
            ProviderKind::WebGpu,
            InferencePlacement::DeviceInterop,
            vec![],
        ),
        Err(ZeroCopyError::EmptyBindings)
    ));
}

#[test]
fn required_zero_copy_rejects_capability_gap_instead_of_staging() {
    let request = request(device(1), ZeroCopyStrictness::Required);
    let mut no_interop = capabilities(device(1));
    no_interop.memory.clear();

    assert!(matches!(
        request.negotiate(&no_interop),
        Err(ZeroCopyError::CapabilityMissing { .. })
    ));
}

#[test]
fn device_identity_mismatch_is_typed_failure() {
    let request = request(device(1), ZeroCopyStrictness::Required);
    let capabilities = capabilities(device(2));

    assert!(matches!(
        request.negotiate(&capabilities),
        Err(ZeroCopyError::DeviceMismatch { .. })
    ));
}

#[test]
fn preferred_zero_copy_reports_actual_staging_fallback() {
    let request = request(device(1), ZeroCopyStrictness::Preferred);
    let mut capabilities = capabilities(device(1));
    capabilities.memory.clear();

    let plan = request
        .negotiate(&capabilities)
        .expect("preferred policy may fallback");
    assert_eq!(plan.actual_placement(), InferencePlacement::HostStaging);
    assert!(plan.fell_back());
}

#[test]
fn required_device_interop_never_falls_back() {
    let request = request(device(1), ZeroCopyStrictness::Required);
    let mut capabilities = capabilities(device(1));
    capabilities.memory.clear();

    assert!(matches!(
        request.negotiate(&capabilities),
        Err(ZeroCopyError::CapabilityMissing { .. })
    ));
}

#[test]
fn allocation_cannot_retire_before_provider_completion() {
    let allocation = ExternalAllocationId(7);
    let gpu_ready =
        SynchronizationToken::new(SyncProducer::Backend, device(1), 4, SyncMechanism::Timeline);
    let provider_done = SynchronizationToken::new(
        SyncProducer::Provider,
        device(1),
        5,
        SyncMechanism::Timeline,
    );
    let mut lease = motionforge_gpu::ExternalMemoryLease::new(
        allocation,
        MemoryOwner::MotionForge,
        device(1),
        MemoryAccess::ReadWrite,
        gpu_ready,
    )
    .unwrap();

    assert!(matches!(
        lease.retire(),
        Err(ZeroCopyError::CompletionPending { .. })
    ));
    lease.complete(provider_done).unwrap();
    lease.retire().unwrap();
    assert!(!lease.is_live());
}

#[test]
fn provider_cannot_bind_before_gpu_completion() {
    let token =
        SynchronizationToken::new(SyncProducer::Backend, device(1), 8, SyncMechanism::Timeline);
    let binding = IoBindingPlan::new(
        "input",
        motionforge_gpu::TensorId::from_raw(1),
        descriptor(TensorMemory::SharedExternal),
        ExternalAllocationId(3),
        MemoryAccess::Read,
    )
    .unwrap();

    assert!(matches!(
        binding.bind_after(token),
        Err(ZeroCopyError::SynchronizationPending { .. })
    ));
}

#[test]
fn io_binding_preserves_allocation_identity_and_reports_zero_copies() {
    let allocation = ExternalAllocationId(11);
    let input = IoBindingPlan::new(
        "input",
        motionforge_gpu::TensorId::from_raw(1),
        descriptor(TensorMemory::SharedExternal),
        allocation,
        MemoryAccess::Read,
    )
    .unwrap()
    .with_lease(ready_lease(allocation, device(1)))
    .unwrap();
    let output = input.output("output").unwrap();
    let report = ZeroCopyExecutionReport::from_bindings(
        ProviderKind::WebGpu,
        InferencePlacement::DeviceInterop,
        vec![input, output],
    )
    .unwrap();

    assert_eq!(report.input_copies(), 0);
    assert_eq!(report.output_copies(), 0);
    assert_eq!(report.bindings()[0].allocation(), allocation);
    assert_eq!(report.bindings()[1].allocation(), allocation);
}

#[test]
fn io_binding_rejects_layout_or_shape_mismatch() {
    let result = IoBindingPlan::new(
        "input",
        motionforge_gpu::TensorId::from_raw(1),
        TensorDescriptor {
            layout: TensorLayout::NCHW,
            ..descriptor(TensorMemory::SharedExternal)
        },
        ExternalAllocationId(1),
        MemoryAccess::Read,
    );

    assert!(matches!(
        result,
        Err(ZeroCopyError::TensorDescriptorMismatch { .. })
    ));
}

#[test]
fn interop_cache_key_changes_for_device_provider_binding_and_sync() {
    let first = request(device(1), ZeroCopyStrictness::Required)
        .with_capabilities(capabilities(device(1)))
        .unwrap();
    let changed_device = request(device(2), ZeroCopyStrictness::Required);
    let changed_provider =
        request(device(1), ZeroCopyStrictness::Required).with_provider(ProviderKind::CoreMl);
    let changed_sync = first.with_sync_mechanism(SyncMechanism::SharedEvent);

    assert_ne!(first.cache_key(), changed_device.cache_key());
    assert_ne!(first.cache_key(), changed_provider.cache_key());
    assert_ne!(first.cache_key(), changed_sync.cache_key());
}

#[test]
fn graph_zero_copy_requires_explicit_external_memory_contract() {
    let mut graph = RenderGraph::new();
    let tensor = graph
        .create_tensor(TensorResource::new(
            "device-input",
            descriptor(TensorMemory::SharedExternal),
        ))
        .unwrap();

    assert!(graph.tensor(tensor).is_some());
    assert!(
        graph
            .validate_zero_copy(request(device(1), ZeroCopyStrictness::Required))
            .is_err()
    );
}
