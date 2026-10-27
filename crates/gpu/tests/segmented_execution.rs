use motionforge_core::{
    AlphaMode, ColorMetadata, ColorSpace, Extent, FrameDesc, PixelFormat, ResourceDimension,
    ScalarType, TensorLayout, TextureDesc, TextureUsage, Timestamp,
};
use motionforge_gpu::{
    ComputePass, ExternalExecutionState, ExternalInferencePass, ExternalOperationIdentity,
    ExternalPassExecutor, ExternalResourceLease, ExternalTensorBinding, InferencePlacement,
    ProviderKind, ProviderPolicy, RenderGraph, SegmentedEvent, SegmentedExecutor, ShaderId,
    TensorConversionKind, TensorConversionPass, TensorConversionPlacement, TensorDescriptor,
    TensorMemory, TensorResource, TensorShape, TraceBackend, TraceEvent, TraceExternalExecutor,
};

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

fn tensor_descriptor() -> TensorDescriptor {
    TensorDescriptor {
        scalar: ScalarType::F32,
        shape: TensorShape::Static(vec![1, 1, 1, 1]),
        layout: TensorLayout::NHWC,
        strides: vec![4, 4, 4, 4],
        alignment: 4,
        memory: TensorMemory::Host,
    }
}

fn rgba_tensor_descriptor() -> TensorDescriptor {
    TensorDescriptor {
        scalar: ScalarType::F32,
        shape: TensorShape::Static(vec![1, 1, 1, 4]),
        layout: TensorLayout::NHWC,
        strides: vec![16, 16, 16, 4],
        alignment: 4,
        memory: TensorMemory::Host,
    }
}

fn graph(with_external: bool) -> motionforge_gpu::RenderPlan {
    let mut graph = RenderGraph::new();
    let texture = graph
        .create_texture(TextureDesc::rgba8_2d(
            1,
            1,
            TextureUsage::STORAGE | TextureUsage::SAMPLED,
        ))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "gpu.prefix".into(),
            shader: ShaderId::new("test.prefix"),
            reads: vec![],
            writes: vec![texture],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    if with_external {
        let descriptor = tensor_descriptor();
        let input = graph
            .import_tensor(TensorResource::new("input", descriptor.clone()))
            .unwrap();
        let output = graph
            .create_tensor(TensorResource::new("output", descriptor.clone()))
            .unwrap();
        graph
            .add_external_inference_pass(ExternalInferencePass {
                label: "external.inference".into(),
                operation: "test.external".into(),
                identity: ExternalOperationIdentity {
                    model_hash: [1; 32],
                    signature_hash: [2; 32],
                    runtime_abi: "trace-1".into(),
                },
                inputs: vec![ExternalTensorBinding {
                    name: "input".into(),
                    tensor: input,
                    descriptor: descriptor.clone(),
                }],
                outputs: vec![ExternalTensorBinding {
                    name: "output".into(),
                    tensor: output,
                    descriptor,
                }],
                provider: ProviderPolicy::required(ProviderKind::Cpu),
                placement: InferencePlacement::HostStaging,
            })
            .unwrap();
    }

    graph
        .add_compute_pass(ComputePass {
            label: "gpu.suffix".into(),
            shader: ShaderId::new("test.suffix"),
            reads: vec![texture],
            writes: vec![],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    graph.finish().unwrap()
}

#[test]
fn graph_segmentation_is_pure_and_preserves_gpu_ranges() {
    let plan = graph(true);
    let segments = plan.segments();

    assert_eq!(segments.len(), 3);
    assert!(segments[0].is_gpu());
    assert!(segments[1].is_external());
    assert!(segments[2].is_gpu());
    assert_eq!(segments[0].label(), "gpu.prefix");
    assert_eq!(segments[1].label(), "external.inference");
    assert_eq!(segments[2].label(), "gpu.suffix");
}

#[test]
fn trace_segmented_execution_orders_staging_external_and_suffix() {
    let plan = graph(true);
    let mut executor = SegmentedExecutor::new(TraceBackend::new(), TraceExternalExecutor::new());

    let execution = executor.execute(&frame(), &plan).unwrap();

    assert_eq!(
        execution.events(),
        &[
            SegmentedEvent::GpuSubmitted { segment: 0 },
            SegmentedEvent::StagingReadback {
                label: "external.inference".into(),
            },
            SegmentedEvent::ExternalInvoked {
                label: "external.inference".into(),
            },
            SegmentedEvent::StagingUpload {
                label: "external.inference".into(),
            },
            SegmentedEvent::ResourcesRetired {
                label: "external.inference".into(),
            },
            SegmentedEvent::GpuSubmitted { segment: 2 },
        ]
    );
    assert_eq!(execution.state(), ExternalExecutionState::Completed);
    assert_eq!(execution.external_invocations(), 1);
    assert_eq!(execution.retired_leases(), 1);
}

#[test]
fn external_failure_prevents_suffix_submission_and_retires_the_lease() {
    let plan = graph(true);
    let mut external = TraceExternalExecutor::new();
    external.fail_next();
    let mut executor = SegmentedExecutor::new(TraceBackend::new(), external);

    let error = executor.execute(&frame(), &plan).unwrap_err();
    assert!(error.is_external_failure());
    assert_eq!(error.state(), ExternalExecutionState::Failed);
    assert_eq!(error.report().external_invocations(), 1);
    assert_eq!(error.report().retired_leases(), 1);
    assert!(
        !error
            .report()
            .events()
            .contains(&SegmentedEvent::GpuSubmitted { segment: 2 })
    );
}

#[test]
fn graphs_without_external_passes_keep_the_single_submit_fast_path() {
    let plan = graph(false);
    let mut executor = SegmentedExecutor::new(TraceBackend::new(), TraceExternalExecutor::new());

    let execution = executor.execute(&frame(), &plan).unwrap();

    assert!(execution.used_single_submit_fast_path());
    assert_eq!(execution.external_invocations(), 0);
    assert_eq!(execution.gpu_submissions(), 1);
}

#[test]
fn trace_backend_encodes_tensor_conversion_in_canonical_step_order() {
    let mut graph = RenderGraph::new();
    let texture = graph
        .import_texture(motionforge_core::TextureDesc::rgba8_2d(
            1,
            1,
            motionforge_core::TextureUsage::COPY_SRC,
        ))
        .unwrap();
    let tensor = graph
        .create_tensor(TensorResource::new("image", rgba_tensor_descriptor()))
        .unwrap();
    graph
        .add_tensor_conversion_pass(TensorConversionPass {
            label: "image-to-tensor".into(),
            kind: TensorConversionKind::ImageToTensor,
            texture,
            tensor,
            placement: TensorConversionPlacement::HostStaging {
                readback_copies: 1,
                upload_copies: 0,
            },
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let mut executor = motionforge_gpu::Executor::new(TraceBackend::new());
    let _submission = executor.execute(&frame(), &plan).unwrap();
    assert!(matches!(
        executor.backend().events(),
        [
            TraceEvent::BeginFrame { .. },
            TraceEvent::EncodeTensorConversion {
                kind: TensorConversionKind::ImageToTensor,
                ..
            },
            TraceEvent::Submit { .. },
        ]
    ));
}

#[test]
fn fake_executor_observes_live_tensor_lease_during_invocation() {
    let plan = graph(true);
    let mut external = LeaseCheckingExecutor::default();
    let mut executor = SegmentedExecutor::new(TraceBackend::new(), &mut external);

    executor.execute(&frame(), &plan).unwrap();

    assert!(external.was_live_during_invocation);
    assert_eq!(external.observed_tensor_count, 2);
}

#[derive(Default)]
struct LeaseCheckingExecutor {
    was_live_during_invocation: bool,
    observed_tensor_count: usize,
}

impl ExternalPassExecutor for &mut LeaseCheckingExecutor {
    type Error = motionforge_gpu::TraceError;

    fn execute(
        &mut self,
        _pass: &ExternalInferencePass,
        lease: &ExternalResourceLease,
    ) -> Result<(), Self::Error> {
        self.was_live_during_invocation = lease.is_active();
        self.observed_tensor_count = lease.tensors().len();
        Ok(())
    }
}
